include("../functions.jl")
# using ITensors
# using ITensorMPS
using DelimitedFiles
using LinearAlgebra
using Base.Threads
# using JLD2

#Differential equation packages 
# using DifferentialEquations
# using NonlinearSolve, SteadyStateDiffEq
using Dates

# option 1 ─ one-liner, zero-padded day (e.g. "Jun30", "Jul07")
today_str = Dates.format(today(), dateformat"Udd")


# Configure BLAS threads
BLAS.set_num_threads(Threads.nthreads())

if length(ARGS) < 7
    error("Usage: julia ED.jl hz T_low N epsilon delta field_theta field_phi")
end

h = parse(Float64, ARGS[1])
T_low = parse(Float64, ARGS[2])
N = parse(Int,ARGS[3])
epsilon = parse(Float64, ARGS[4])  # XXZ anisotropy parameter 
delta = parse(Float64, ARGS[5])  # bond anisotropy parameter
field_theta = parse(Float64, ARGS[6])
field_phi = parse(Float64, ARGS[7])

field_direction = [
    sin(field_theta) * cos(field_phi),
    sin(field_theta) * sin(field_phi),
    cos(field_theta)
]


J = 1.0

params = (
    N = N,
    J=J,  
    epsilon = epsilon,
    delta = delta,
    h = h*J,
    n_excited = 299,
    field_direction = field_direction,
)



function calculate_hz_point(N,J,epsilon,delta,h,n_excited,field_direction)
    dim = 2^N 
    cut_dim = n_excited +1 
    T_low = 0.03*J

    #asign magnetic field 
    hx = h * field_direction[1]
    hy = h * field_direction[2]
    hz = h * field_direction[3]

    # H = psi_in -> H_Ising(J,h,0.0,N,dim,psi_in) #transverse field Ising model

    # H = psi_in -> H_Ising_XY(Jz,Jxy,-hx,-hy,-hz,N,dim,psi_in)  #XY model in general field
    H = psi_in -> H_Dimerized_XXZ(J,delta,epsilon,hz,N,dim,psi_in)
    # H = psi_in -> H_SSM(J1,J2,-hz,Lx,Ly,N,dim,psi_in)
    w,v = Arpack_ED(H,dim,cut_dim;IsReal=false)
    println("-"^20*"energies"*"-"^20)
    println(w)
    println("-"^50)

    #compute magnetization 
    magz = magz_finite_T(N,dim,w,v,T_low)
    magz_0 = magz_spin(N,dim,v[:,1])
     
    return w,v,magz,magz_0
end

# Run and save results
w,v,magz,magz_0= calculate_hz_point(params...)

using DelimitedFiles         # already in your script, but harmless to repeat
using Printf

# alpha_str  = string(round(α; sigdigits = 3))
spec_folder = "spectrum_" * today_str * "_$(N)" * "_epsilon_$(epsilon)_delta_$(delta)_field_theta_$( @sprintf("%.2f", field_theta) )_phi_$( @sprintf("%.2f", field_phi) )"
eigvecs_folder="eigenvectors_"* today_str * "_$(N)" * "_epsilon_$(epsilon)_delta_$(delta)_field_theta_$( @sprintf("%.2f", field_theta) )_phi_$( @sprintf("%.2f", field_phi) )"

# ── make sure the output directories exist ──────────────────────────────────
for dir in (spec_folder, eigvecs_folder)
    isdir(dir) || mkpath(dir)          # mkpath is in Base
end

# ── build file names (joinpath keeps things OS-independent) ─────────────────
spec_file = joinpath(spec_folder,
                     @sprintf("spec_%d_%.4f_%.4f.dat", params.N, h, T_low))
eig_file  = joinpath(eigvecs_folder,
                     @sprintf("eig_%d_%.4f_%.4f.jls",  params.N, h, T_low))

# ── save spectrum + magnetisation summary ───────────────────────────────────
open(spec_file, "w") do io
    println(io, "# N  h  T_low  magz  magz_0")
    @printf(io,   "%d %.12g %.12g %.12g %.12g\n",
                  params.N, h, T_low, magz, magz_0)
    println(io, "# Energies")
    for e in w
        @printf(io, "%.12g\n", e)
    end
end

# ── save eigenvectors (each column = eigenstate) ────────────────────────────
# writedlm(eig_file, v)  
using Serialization

open(eig_file, "w") do io
    serialize(io, v)
end

println("Saved spectrum   →  $(spec_file)")
println("Saved eigenvecs  →  $(eig_file)")