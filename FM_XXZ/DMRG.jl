include("../functions.jl") # 保持引入通用工具
using ITensors
using ITensorMPS
using Printf
using Dates
using Serialization
using LinearAlgebra
using Statistics

# ==========================================
# 0. 辅助函数：计算 Mz 和 Mx
# ==========================================
function compute_mz(psi, N)
    Sz_sites = expect(psi, "Sz"; sites=1:N)               
    mz_avg   = 2 * mean(Sz_sites) # 乘以 2 是因为 S=1/2，使其归一化到 [-1, 1]
    return mz_avg
end

function compute_mx(psi, N)
    Sx_sites = expect(psi, "Sx"; sites=1:N)               
    mx_avg   = 2 * mean(Sx_sites)
    return mx_avg
end

# 设置 BLAS 线程数
BLAS.set_num_threads(Threads.nthreads())
ITensors.Strided.set_num_threads(1) 

# ==========================================
# 1. 解析命令行参数
# ==========================================
if length(ARGS) < 7
    error("Usage: julia DMRG_FMXXZ.jl h_input T_low N J epsilon field_theta field_phi")
end

h_input     = parse(Float64, ARGS[1])
T_low       = parse(Float64, ARGS[2]) # DMRG 算基态不直接用，但保留以对齐 Python 脚本和命名
N           = parse(Int,     ARGS[3])
J           = parse(Float64, ARGS[4]) # 铁磁耦合常数 J = 1.0
epsilon     = parse(Float64, ARGS[5]) # 异向性参数 epsilon = 2.0
field_theta = parse(Float64, ARGS[6])
field_phi   = parse(Float64, ARGS[7])

# 计算横向磁场分量 hx
# 假设按照球坐标投影: hx = h * sin(theta) * cos(phi)
hx = h_input * sin(field_theta) * cos(field_phi)

println("Running DMRG (FM-XXZ): N=$N, hx=$hx, J=$J, epsilon=$epsilon")

# ==========================================
# 2. 构建 Hamiltonian (AutoMPO) - PBC
# ==========================================
# 横向场 hx 破坏了 U(1) 对称性 (Sz 不守恒)，必须关闭 QN 守恒
sites = siteinds("S=1/2", N; conserve_qns=false)

ampo = AutoMPO()

# 构造哈密顿量 (Periodic Boundary Conditions)
for j in 1:N
    j_next = (j % N) + 1  # PBC 边界处理

    # --- 1. FM-XXZ Interaction ---
    # -J * (Sx Sx + Sy Sy + epsilon Sz Sz)
    add!(ampo, -J,           "Sx", j, "Sx", j_next)
    add!(ampo, -J,           "Sy", j, "Sy", j_next)
    add!(ampo, -J * epsilon, "Sz", j, "Sz", j_next)
end

# --- 2. Transverse Magnetic Field ---
# -hx * Sx
for j in 1:N
    add!(ampo, -hx, "Sx", j)
end

H = MPO(ampo, sites)

# ==========================================
# 3. 运行 DMRG
# ==========================================
# 设定 Sweeps 参数
# 因为 PBC (周期性边界条件) 在 1D DMRG 中会引入长程纠缠，maxdim 需要设置得稍大一些
sweeps = Sweeps(50) 
maxdim!(sweeps, 10, 20, 50, 100, 200, 400, 800) # 进一步放开了最大 bond dimension 限制
cutoff!(sweeps, 1E-8) 
noise!(sweeps, 1E-5, 1E-6, 1E-7, 1E-8, 0.0) 

# 初始波函数 (随机 MPS)
psi0 = randomMPS(sites, 10)

# 运行 DMRG
energy, psi = dmrg(H, psi0, sweeps)

# ==========================================
# 4. 计算观测量
# ==========================================
magz_avg = compute_mz(psi, N)
magx_avg = compute_mx(psi, N)

println("-"^50)
println("Ground State Energy    = $energy")
println("Magnetization Mz (avg) = $magz_avg")
println("Magnetization Mx (avg) = $magx_avg")
println("-"^50)

# ==========================================
# 5. 保存结果
# ==========================================
today_str = Dates.format(today(), dateformat"udd") # 使用 udd 格式输出如 Mar13

folder_base = "FMXXZ_spectrum_$(today_str)_N$(N)_J$(J)_eps$(epsilon)_theta$(@sprintf("%.2f", field_theta))"

if !isdir(folder_base)
    mkpath(folder_base)
end

# 文件名
filename_dat = joinpath(folder_base, @sprintf("obs_h_%.4f.dat", h_input))
# filename_mps = joinpath(folder_base, @sprintf("mps_h_%.4f.jls", h_input))

# 保存观测值 (追加了 Mx)
open(filename_dat, "w") do io
    println(io, "# h_input  hx  Energy  Mz_avg  Mx_avg")
    @printf(io, "%.12g %.12g %.12g %.12g %.12g \n", h_input, hx, energy, magz_avg, magx_avg)
end

# open(filename_mps, "w") do io
#     serialize(io, psi)
# end

println("Saved results to $filename_dat")