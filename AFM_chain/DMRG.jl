include("../functions.jl") 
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


BLAS.set_num_threads(Threads.nthreads())
ITensors.Strided.set_num_threads(1) 


if length(ARGS) < 7
    error("Usage: julia DMRG.jl h T_low N epsilon delta field_theta field_phi")
end

h_input     = parse(Float64, ARGS[1])
T_low       = parse(Float64, ARGS[2]) 
N           = parse(Int,     ARGS[3])
epsilon     = parse(Float64, ARGS[4]) #
delta       = parse(Float64, ARGS[5]) # Dimerization
field_theta = parse(Float64, ARGS[6])
field_phi   = parse(Float64, ARGS[7])


hz = h_input * cos(field_theta)

J = 1.0

println("Running DMRG with: N=$N, h=$h_input (hz=$hz), epsilon=$epsilon, delta=$delta")


sites = siteinds("S=1/2", N)


# Build MPO via AutoMPO
ampo = AutoMPO()
for j in 1:N-1
    j_next = j%(N-1)+1  
    if (j-1) % 2 == 0
        J_bond = J * (1.0 + delta) 
    else
        J_bond = J * (1.0 - delta) 
    end
    add!(ampo, J_bond, "Sx", j, "Sx", j_next)
    add!(ampo, J_bond, "Sy", j, "Sy", j_next)
    add!(ampo, epsilon* J_bond, "Sz", j, "Sz", j_next)
end
# Zeeman term with the same sign convention as your ED: -hz * Sz
for j in 1:N
    add!(ampo, -hz, "Sz", j)
end
H = MPO(ampo, sites)


sweeps = Sweeps(50) 
maxdim!(sweeps, 10, 20, 50, 100, 200) 
cutoff!(sweeps, 1E-8)
noise!(sweeps, 1E-6, 1E-7, 1E-8, 0.0) 


psi0 = randomMPS(sites, 10)


energy, psi = dmrg(H, psi0, sweeps)



magz_avg = compute_mz(psi,N)




println("Ground State Energy = $energy")
println("Magnetization per site = $magz_avg")

today_str = Dates.format(today(), dateformat"Udd")
folder_base = "DMRG_spectrum_$(today_str)_N$(N)_eps$(epsilon)_delta$(delta)"
if !isdir(folder_base)
    mkpath(folder_base)
end


filename_dat = joinpath(folder_base, @sprintf("obs_h_%.4f.dat", h_input))
filename_mps = joinpath(folder_base, @sprintf("mps_h_%.4f.jls", h_input))


open(filename_dat, "w") do io
    println(io, "# h  Energy  Mz_avg")
    @printf(io, "%.12g %.12g %.12g \n", h_input, energy, magz_avg)
end


println("Saved results to $filename_dat")

