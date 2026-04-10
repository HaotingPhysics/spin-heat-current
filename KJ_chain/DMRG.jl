include("../functions.jl") # 保持引入通用工具
using ITensors
using ITensorMPS
using Printf
using Dates
using Serialization
using LinearAlgebra
using Statistics

function compute_mz(psi,N)
    Sz_sites = expect(psi, "Sz"; sites=1:N)               
    mz_avg   = 2 * mean(Sz_sites)
    return mz_avg
end

# 设置 BLAS 线程数
BLAS.set_num_threads(Threads.nthreads())
ITensors.Strided.set_num_threads(1) 

# ==========================================
# 1. 解析命令行参数
# ==========================================
if length(ARGS) < 7
    error("Usage: julia DMRG_KJ.jl h T_low N K delta field_theta field_phi")
end

h_input     = parse(Float64, ARGS[1])
T_low       = parse(Float64, ARGS[2]) 
N           = parse(Int,     ARGS[3])
K           = parse(Float64, ARGS[4]) # 这里我们将 epsilon 参数用作 Kitaev 强度 K
J           = parse(Float64, ARGS[5]) # Kitaev-Heisenberg 模型通常J是均匀的，delta 暂时保留但设为未使用
field_theta = parse(Float64, ARGS[6])
field_phi   = parse(Float64, ARGS[7])

# 参数映射
K_val = K    # 对应命令行的 K 位置
J     = 1.0        # Heisenberg 相互作用通常设为能量单位

# 计算磁场分量 (假设 field_theta=0 对应 Z 轴)
hz = h_input * cos(field_theta)

println("Running DMRG (Kitaev-Heisenberg): N=$N, h=$h_input, J=$J, K=$K_val")

# ==========================================
# 2. 构建 Hamiltonian (OpSum/AutoMPO) - PBC
# ==========================================
# [关键修改] Kitaev 模型破坏 U(1) 对称性 (Sz 不守恒)，必须关闭 QN 守恒
sites = siteinds("S=1/2", N; conserve_qns=false)

# Build MPO via AutoMPO
ampo = AutoMPO()

# 注意：为了正确处理 PBC，循环应该从 1 到 N
for j in 1:N
    # 标准 PBC 邻居索引: (j % N) + 1
    # 这样 N 的邻居是 1，形成闭环
    j_next = (j % N) + 1  

    # --- 1. Heisenberg Term (J * S.S) ---
    # 作用在所有键上
    add!(ampo, J, "Sx", j, "Sx", j_next)
    add!(ampo, J, "Sy", j, "Sy", j_next)
    add!(ampo, J, "Sz", j, "Sz", j_next)

    # --- 2. Kitaev Term (Alternating Bond) ---
    # 奇数键 (1-2, 3-4...): K * Sx * Sx
    # 偶数键 (2-3, 4-5...): K * Sy * Sy
    if isodd(j)
        add!(ampo, K_val, "Sx", j, "Sx", j_next)
    else
        add!(ampo, K_val, "Sy", j, "Sy", j_next)
    end
end

# Zeeman term: -hz * Sz
for j in 1:N
    add!(ampo, -hz, "Sz", j)
end

H = MPO(ampo, sites)

# ==========================================
# 3. 运行 DMRG
# ==========================================
# 设置 Sweeps (Kitaev 模型收敛较慢，建议适当增加 bond dimension)
sweeps = Sweeps(50) 
maxdim!(sweeps, 10, 20, 50, 100, 200, 400) # 稍微加大了 maxdim 以应对无对称性情况
cutoff!(sweeps, 1E-8) 
noise!(sweeps, 1E-6, 1E-7, 1E-8, 0.0) 

# 初始波函数 (随机 MPS)
psi0 = randomMPS(sites, 10)

# 运行
energy, psi = dmrg(H, psi0, sweeps)

# ==========================================
# 4. 计算观测量
# ==========================================
# 4.1 平均磁化强度 Mz
magz_avg = compute_mz(psi,N)

println("Ground State Energy = $energy")
println("Magnetization per site = $magz_avg")

# ==========================================
# 5. 保存结果
# ==========================================
today_str = Dates.format(today(), dateformat"Udd")
# 修改文件夹前缀为 KH (Kitaev-Heisenberg) 以免混淆
folder_base = "KH_spectrum_$(today_str)_N$(N)_K$(K_val)_J$(J)"

if !isdir(folder_base)
    mkpath(folder_base)
end

# 文件名
filename_dat = joinpath(folder_base, @sprintf("obs_h_%.4f.dat", h_input))
# filename_mps = joinpath(folder_base, @sprintf("mps_h_%.4f.jls", h_input))

# 保存观测值
open(filename_dat, "w") do io
    println(io, "# h  Energy  Mz_avg")
    @printf(io, "%.12g %.12g %.12g \n", h_input, energy, magz_avg)
end

# 保存 MPS
# open(filename_mps, "w") do io
#     serialize(io, psi)
# end

println("Saved results to $filename_dat")