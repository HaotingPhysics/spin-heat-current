include("../functions.jl")
using DelimitedFiles
using LinearAlgebra
using Base.Threads
using Printf
using Dates
using QuadGK          # 引入高精度积分
using Interpolations  # 引入插值包

# 配置 BLAS 线程
# BLAS.set_num_threads(Threads.nthreads())
BLAS.set_num_threads(1)

# --- 辅助函数：Lorentzian 展宽 ---
@inline function lorentzian(x, eta)
    return (1.0 / pi) * eta / (x^2 + eta^2)
end

# --- 通用 Operator Wrapper ---
function apply_local_op(psi_in, dim, site, op_type, theta, phi)
    if op_type == "x"
        return Sx_op_spin(psi_in, dim, site)
    elseif op_type == "y"
        return Sy_op_spin(psi_in, dim, site)
    elseif op_type == "z"
        return Sz_op_spin(psi_in, dim, site)
    elseif op_type == "parallel"
        st, ct = sin(theta), cos(theta)
        sp, cp = sin(phi), cos(phi)
        return (st * cp) .* Sx_op_spin(psi_in, dim, site) .+ 
               (st * sp) .* Sy_op_spin(psi_in, dim, site) .+ 
               (ct)      .* Sz_op_spin(psi_in, dim, site)
    elseif op_type == "perp"
        st, ct = sin(theta), cos(theta)
        sp, cp = sin(phi), cos(phi)
        return (ct * cp) .* Sx_op_spin(psi_in, dim, site) .+ 
               (ct * sp) .* Sy_op_spin(psi_in, dim, site) .- 
               (st)      .* Sz_op_spin(psi_in, dim, site)
    else
        error("Unknown operator type: $op_type")
    end
end

# --- Main Calculation Script ---

if length(ARGS) < 9
    error("Usage: julia heat_current.jl hz T_sys spec_dir eig_dir spectral_density_file N dis_op field_theta field_phi J")
end

hz = parse(Float64, ARGS[1])
T_sys_input = parse(Float64, ARGS[2])
spec_dir = ARGS[3]
eig_dir = ARGS[4]
spectral_density_file = ARGS[5]
N = parse(Int, ARGS[6])
dis_op = ARGS[7]
field_theta = parse(Float64, ARGS[8])  
field_phi = parse(Float64, ARGS[9])
J_input = parse(Float64, ARGS[10])  # Exchange coupling strength

J_coupling = 2.0 
T_sys = T_sys_input # meV 
Delta_T = 0.05 * T_sys 
T_low = T_sys - Delta_T / 2.0

# --- 展宽参数设置 ---
# 注意：eta 必须大于 omega_step，否则网格会漏掉峰值
eta = 0.02 
omega_max = 8.0 
# 优化: 将步长减小到 eta 的 1/10，保证峰形采样足够密
omega_step = 0.0005  
omega_grid = collect(range(omega_step, omega_max, step=omega_step))



today_str = Dates.format(today(), dateformat"Udd")
foldername = "heat_lrt_interp_$(dis_op)_$(today_str)_T_$(T_sys)_eta_$(eta)_N_$(N)_J_$(J_input)"
if !isdir(foldername)
    mkdir(foldername)
end

function calculate_heat_current_smooth()
    dim = 2^N 
    
    T_bath_array = collect(range(T_low, T_low + Delta_T, length=N))
    
    println("Loading eigenvalues and eigenvectors for hz = $hz ...")
    w, v = load_spec(spec_dir, eig_dir, hz)
    w = real(w)*J_input/J_coupling
    
    cut_dim = length(w)
    println("Dimension: 2^$N. Loaded $cut_dim eigenstates.")
    
    E0 = w[1]
    w_shifted = w .- E0
    
    # 计算 Boltzmann 权重
    beta_sys = 1.0 / T_sys 
    boltzmann_factors = exp.(-beta_sys .* w_shifted)
    Z = sum(boltzmann_factors)
    P = boltzmann_factors ./ Z
    
    println("Using spectral density: $spectral_density_file")
    J_func_raw = load_interpolator(spectral_density_file)
    J_func = omega -> J_func_raw(omega) * (hz * 2.0)^2 

    local_currents = zeros(Float64, N)
    
    println("Starting calculation loop over sites...")
    
    @threads for site in 1:N
        T_bath = T_bath_array[site]
        
        # --- A. 构建连续谱函数 S_abs(omega) 数组 ---
        # 这一步保留了你的"逼近热力学极限"的物理图像
        S_abs_spectrum = zeros(Float64, length(omega_grid))
        
        M_small = zeros(ComplexF64, cut_dim, cut_dim)
        for m in 1:cut_dim
            psi_m = @view v[:, m]
            phi_m = apply_local_op(psi_m, dim, site, dis_op, field_theta, field_phi)
            M_small[:, m] = v' * phi_m
        end
        M2 = abs2.(M_small)
        
        # 累加 Lorentzian
        for m in 1:cut_dim
            if P[m] < 1e-12; continue; end
            for n in 1:cut_dim
                diff_E = w_shifted[n] - w_shifted[m]
                if diff_E <= 1e-9; continue; end # 只看正频率
                
                weight = P[m] * M2[n, m]
                if weight < 1e-12; continue; end
                
                # 广播加法
                @. S_abs_spectrum += weight * lorentzian(omega_grid - diff_E, eta)
            end
        end
        
        # --- B. 使用 QuadGK 进行高精度积分 ---
        # 1. 创建插值对象：将离散的 spectrum 变成连续函数
        # Linear 插值对于 Lorentzian 是安全的（不会产生龙格现象震荡），只要网格够细
        itp_S = linear_interpolation(omega_grid, S_abs_spectrum, extrapolation_bc=0.0)

        # 2. 定义完整的被积函数
        # 这个函数接受任意 continuous 的 w，并在该点精确计算 Bose 因子和 J(w)
        function integrand_func(w)
            # 边界检查
            if w < omega_grid[1] || w > omega_grid[end]
                return 0.0
            end
            
            # 获取插值后的 S_abs 值
            S_val = itp_S(w)
            
            # 在积分点 w 处精确计算物理因子
            # 避免除以零
            if w < 1e-9; return 0.0; end
            
            nb_sys  = 1.0 / (exp(w / T_sys) - 1.0)
            nb_bath = 1.0 / (exp(w / T_bath) - 1.0)
            
            J_val = J_func(w)
            
            # 你的公式项
            term_struct = S_val / (1.0 + nb_sys)
            term_drive = nb_bath - nb_sys
            
            # 2pi * w * J * S_eff * Drive
            return (2 * pi) * w * J_val * term_struct * term_drive
        end
        
        # 3. 执行自适应积分
        # rtol=1e-4 对于这种物理问题通常足够精确且快速
        val, err = quadgk(integrand_func, omega_grid[1], omega_grid[end], rtol=1e-4)
        
        current_site = val
        
        local_currents[site] = current_site
        
        @printf("Site %d: I_in = %.6e\n", site, current_site)
    end
    
    # 6. 计算 Bond Currents
    bond_currents = compute_current_bond(N, local_currents)
    
    return bond_currents, local_currents
end

# --- 执行 ---

println("Starting Interpolated LRT calculation (N=$N, eta=$eta)")
bond_currents, local_injections = calculate_heat_current_smooth()

# 保存
data_bond = [hz; bond_currents]'
file_bond = foldername * "/bond_currents_hz_$(hz).txt"
writedlm(file_bond, data_bond)

println("Done.")