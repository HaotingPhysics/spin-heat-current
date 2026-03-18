# using ITensors
# using ITensorMPS
using DelimitedFiles
using Base.Threads
using Arpack
using LinearAlgebra
using LinearMaps
using CSV
using Interpolations
using DataFrames
using Printf 
# using JLD2
using Serialization

function get_cut_dim(w::AbstractVector{<:Real}, T_low::Real)
    threshold = 80 * T_low
    # findlast gives the last index where condition is true
    idx = findlast(x -> x < threshold, w)
    cut_dim = isnothing(idx) ? 10 : idx
    if cut_dim >120 
        return 120 
    else 
        return cut_dim
    end 
end


function save_data_to_file(filename, data)
    writedlm(filename, data, ',')
    println("Saved data to file -- $filename.")
end


#spin tool box 
function bit_Value(s::Int,i::Int)
    return s>>(i) &1
end

function flip(s::Int, i::Int, j::Int)
    mask = (1 << i) ⊻ (1 << j)
    flip_s = s ⊻ mask
    return flip_s
end

function flip_1(s::Int ,i::Int)
    mask = (1<<i)
    flip_s = s ⊻ mask 
    return flip_s 
end

function norm(psi)
    return real(dot(psi,psi))
end

function normalize(phi) 
    return phi/sqrt(norm(phi))
end


# function S_D_ES_op(psi::MPS, sites::Vector{Index}, i::Int)
#     """
#     Apply the operator (a + a†) on boson site `i` of MPS `psi`.

#     # Arguments
#     - `psi::MPS`: the input MPS
#     - `sites::Vector{Index}`: the site indices used to build the MPS
#     - `i::Int`: the boson site index (must be even)
#     # Returns
#     - `psi_out::MPS`: resulting MPS after applying (a + a†) on site `i`
#     """

#     @assert iseven(i) "Site index $i must be an even number (boson site)"


#     ai_op = op("A",sites,i)
#     ai_dagger_op = op("Adag",sites,i)
#     psi_out = sum(apply(ai_op,psi),apply(ai_dagger_op,psi))
#     return psi_out
# end

function compute_overlap_array(w,v,n_excited,sites,i)
    overlap_array = zeros(Float64,n_excited+1)
    overlap_array[1] = 0.0 
    psi_gs = v[1]
    S_psi_gs = S_D_ES_op(psi_gs,sites,2*i)
    for a in eachindex(overlap_array)
        psi_a = v[a]
        overlap_array[a] = abs2(inner(psi_a,S_psi_gs))
    end 
    return overlap_array
end


# function Sx_D_op(psi::MPS, sites::Vector{Index{Int64}}, i::Int)
#     """
#     Apply Sx operator on spin site `i` of MPS `psi`.
#     """
#     Sx_op = op("Sx", sites, i)
#     psi_out = apply(Sx_op, psi; site=i)
#     return psi_out
# end

# function Sz_D_op(psi::MPS,sites,i::Int)
#     Sz_op = op("Sz",sites,i)
#     psi_out = apply(Sz_op,psi;site=i)
#     return psi_out
# end

function L_cutoff_Sx_Sz(cut_dim,w,v,beta,gamma,Lambda,j,sites)
    L_mat = zeros(ComplexF64,(cut_dim,cut_dim))
    @threads for i in 1:(cut_dim*cut_dim)
        # Compute the values of m and n from i
        m = div(i - 1, cut_dim) + 1
        n = mod(i - 1, cut_dim) + 1 
        w_m = w[m]
        w_n = w[n]
        psi_m = v[m]
        psi_n = v[n]
        X_mn = inner(psi_m,Sx_D_op(psi_n,sites,j)) +inner(psi_m,Sz_D_op(psi_n,sites,j))
        L_mat[m,n] = sqrt(2*π*Gamma_BR_Ohmic(w_n-w_m,beta,gamma,Lambda))*X_mn 
    end 
    return L_mat
end

function L_cutoff_Sx(cut_dim,w,v,beta,gamma,Lambda,j,sites)
    L_mat = zeros(ComplexF64,(cut_dim,cut_dim))
    @threads for i in 1:(cut_dim*cut_dim)
        # Compute the values of m and n from i
        m = div(i - 1, cut_dim) + 1
        n = mod(i - 1, cut_dim) + 1 
        w_m = w[m]
        w_n = w[n]
        psi_m = v[m]
        psi_n = v[n]
        X_mn = inner(psi_m,Sx_D_op(psi_n,sites,j)) 
        L_mat[m,n] = sqrt(2*π*Gamma_BR_Ohmic(w_n-w_m,beta,gamma,Lambda))*X_mn 
    end 
    return L_mat
end

function Sx_op_spin(psi_in,dim,i)
    psi_out = zeros(ComplexF64,dim)
    @threads for a_index in eachindex(psi_in)
        a = a_index -1 
        b = flip_1(a,i-1)
        b_index = b+1 
        psi_out[a_index] += 0.5*psi_in[b_index]
    end 
    return psi_out 
end

function Sy_op_spin(psi_in,dim,i)
    psi_out = zeros(ComplexF64,dim)
    @threads for a_index in eachindex(psi_in)
        a = a_index -1 
        b = flip_1(a,i-1)
        b_index = b+1 
        if bit_Value(b,i-1) ==1 
            psi_out[a_index] += (0.5im)*psi_in[b_index]
        else 
            psi_out[a_index] -= (0.5im)*psi_in[b_index]
        end 
    end 
    return psi_out 
end

function Sz_op_spin(psi_in,dim,i)
    psi_out=zeros(ComplexF64,dim)
    @threads for a_index in eachindex(psi_in)
        a = a_index -1 
        if bit_Value(a,i-1) ==1 
            psi_out[a_index] += 0.5*psi_in[a_index]
        else 
            psi_out[a_index] += (-0.5)*psi_in[a_index]
        end 
    end 
    return psi_out
end

function realb_op(psi_in,N,M,dim,i)
    psi_out = zeros(ComplexF64,dim)
    @threads for a_index in eachindex(psi_in)
        a=a_index -1 
        p,s = state_sep(a,N)
        j = i-1
        np_i = p_num_phonon(p,j,M)
        if np_i >0 
            p2 = p_annihilate_1(p,j,M)
            b2 = state_label(p2,s,N)
            b2_index = b2+1 
            # psi_out[a_index] += (Float64(bit_Value(s2,i)-0.5))*0.5*lambda*sqrt(np_i)*psi_in[b2_index]
            psi_out[a_index] += 0.5*sqrt(np_i)*psi_in[b2_index]
        end 

        if np_i<M-1 
            p3= p_create_1(p,j,M)
            b3 = state_label(p3,s,N)
            b3_index = b3+1 
            # psi_out[a_index] += (Float64(bit_Value(s3,i)-0.5))*0.5*lambda*sqrt(np_i+1)*psi_in[b3_index]
            psi_out[a_index] += 0.5*sqrt(np_i+1)*psi_in[b3_index]
        end 
    end 
    return psi_out 
end

function imagb_op(psi_in,N,M,dim,i)
    psi_out = zeros(ComplexF64,dim)
    j = i-1
    @threads for a_index in eachindex(psi_in)
        a=a_index -1 
        p,s = state_sep(a,N)
        np_i = p_num_phonon(p,j,M)
        if np_i >0 
            p2 = p_annihilate_1(p,j,M)
            b2 = state_label(p2,s,N)
            b2_index = b2+1 
            # psi_out[a_index] += (Float64(bit_Value(s2,i)-0.5))*0.5*lambda*sqrt(np_i)*psi_in[b2_index]
            psi_out[a_index] += (-0.5im)*sqrt(np_i)*psi_in[b2_index]
        end 

        if np_i<M-1 
            p3= p_create_1(p,j,M)
            b3 = state_label(p3,s,N)
            b3_index = b3+1 
            # psi_out[a_index] += (Float64(bit_Value(s3,i)-0.5))*0.5*lambda*sqrt(np_i+1)*psi_in[b3_index]
            psi_out[a_index] +=(0.5im)*sqrt(np_i+1)*psi_in[b3_index]
        end 
    end
    return psi_out
end

function L_cutoff_Sx_spin(cut_dim,dim,w,v,beta,lambda,j,Gamma)
    L_mat = zeros(ComplexF64,(cut_dim,cut_dim))
    @threads for i in 1:(cut_dim*cut_dim)
        # Compute the values of m and n from i
        m = div(i - 1, cut_dim) + 1
        n = mod(i - 1, cut_dim) + 1 
        w_m = w[m]
        w_n = w[n]
        psi_m = v[:,m]
        psi_n = v[:,n]
        X_mn = dot(psi_m,Sx_op_spin(psi_n,dim,j))
        L_mat[m,n] = sqrt(2*π*lambda^2*Gamma(w_n-w_m,beta))*X_mn
        # X_mn = inner(psi_m,Sx_D_op(psi_n,sites,j)) 
        # L_mat[m,n] = sqrt(2*π*Gamma_BR_Ohmic(w_n-w_m,beta,gamma,Lambda))*X_mn 
    end 
    return L_mat
end

function L_cutoff_Sxy_spin(cut_dim,dim,w,v,beta,lambda,j,Gamma)
    L_mat = zeros(ComplexF64,(cut_dim,cut_dim))
    @threads for i in 1:(cut_dim*cut_dim)
        m = div(i - 1, cut_dim) + 1
        n = mod(i - 1, cut_dim) + 1 
        w_m = w[m]
        w_n = w[n]
        psi_m = v[:,m]
        psi_n = v[:,n]
        X_mn = (1/sqrt(2))*dot(psi_m,Sx_op_spin(psi_n,dim,j)+Sy_op_spin(psi_n,dim,j))
        L_mat[m,n] = sqrt(2*π*lambda^2*Gamma(w_n-w_m,beta))*X_mn
    end 
    return L_mat 
end

function L_cutoff_Sz_spin(cut_dim,dim,w,v,beta,lambda,j,Gamma)
    L_mat = zeros(ComplexF64,(cut_dim,cut_dim))
    @threads for i in 1:(cut_dim*cut_dim)
        m = div(i - 1, cut_dim) + 1
        n = mod(i - 1, cut_dim) + 1 
        w_m = w[m]
        w_n = w[n]
        psi_m = v[:,m]
        psi_n = v[:,n]
        X_mn = dot(psi_m,Sz_op_spin(psi_n,dim,j))
        L_mat[m,n] = sqrt(2*π*lambda^2*Gamma(w_n-w_m,beta))*X_mn
        # X_mn = inner(psi_m,Sx_D_op(psi_n,sites,j)) 
        # L_mat[m,n] = sqrt(2*π*Gamma_BR_Ohmic(w_n-w_m,beta,gamma,Lambda))*X_mn 
    end 
    return L_mat
end

function L_cutoff_spin_theta_parallel(cut_dim,dim,w,v,beta,lambda,j,Gamma,theta)
    L_mat = zeros(ComplexF64,(cut_dim,cut_dim))
    @threads for i in 1:(cut_dim*cut_dim)
        m = div(i - 1, cut_dim) + 1
        n = mod(i - 1, cut_dim) + 1 
        w_m = w[m]
        w_n = w[n]
        psi_m = v[:,m]
        psi_n = v[:,n]
        X_mn = dot(psi_m,cos(theta)*Sz_op_spin(psi_n,dim,j)+sin(theta)*Sx_op_spin(psi_n,dim,j))
        L_mat[m,n] = sqrt(2*π*lambda^2*Gamma(w_n-w_m,beta))*X_mn
    end 
    return L_mat 
end

function L_cutoff_spin_theta_perp(cut_dim,dim,w,v,beta,lambda,j,Gamma,theta)
    L_mat = zeros(ComplexF64,(cut_dim,cut_dim))
    @threads for i in 1:(cut_dim*cut_dim)
        m = div(i - 1, cut_dim) + 1
        n = mod(i - 1, cut_dim) + 1 
        w_m = w[m]
        w_n = w[n]
        psi_m = v[:,m]
        psi_n = v[:,n]
        X_mn = dot(psi_m,-sin(theta)*Sz_op_spin(psi_n,dim,j)+cos(theta)*Sx_op_spin(psi_n,dim,j))
        L_mat[m,n] = sqrt(2*π*lambda^2*Gamma(w_n-w_m,beta))*X_mn
    end 
    return L_mat 
    
end

function L_cutoff_Sy_spin(cut_dim,dim,w,v,beta,lambda,j,Gamma)
    L_mat = zeros(ComplexF64,(cut_dim,cut_dim))
    @threads for i in 1:(cut_dim*cut_dim)
        m = div(i - 1, cut_dim) + 1
        n = mod(i - 1, cut_dim) + 1 
        w_m = w[m]
        w_n = w[n]
        psi_m = v[:,m]
        psi_n = v[:,n]
        X_mn = dot(psi_m,Sy_op_spin(psi_n,dim,j))
        L_mat[m,n] = sqrt(2*π*lambda^2*Gamma(w_n-w_m,beta))*X_mn
        # X_mn = inner(psi_m,Sx_D_op(psi_n,sites,j)) 
        # L_mat[m,n] = sqrt(2*π*Gamma_BR_Ohmic(w_n-w_m,beta,gamma,Lambda))*X_mn 
    end 
    return L_mat
end




function L_cutoff_ES(N,M,cut_dim,dim,w,v,beta,lambda,j,Gamma)
    L_mat = zeros(ComplexF64,(cut_dim,cut_dim))
    @threads for i in 1:(cut_dim*cut_dim)
        m = div(i - 1, cut_dim) + 1
        n = mod(i - 1, cut_dim) + 1 
        w_m = w[m]
        w_n = w[n]
        psi_m = v[:,m]
        psi_n = v[:,n]
        X1_mn = dot(psi_m,realb_op(psi_n,N,M,dim,j))
        X2_mn = dot(psi_m,imagb_op(psi_n,N,M,dim,j))
        L_mat[m,n] = sqrt(2)*sqrt(2*π*Gamma(w_n-w_m,beta))*(X1_mn)
    end 
    return L_mat
end


function L_cutoff_Sz(cut_dim,w,v,beta,gamma,Lambda,j,sites)
    # Sz dissipator 
    L_mat = zeros(ComplexF64,(cut_dim,cut_dim))
    @threads for i in 1:(cut_dim*cut_dim)
        m = div(i - 1, cut_dim) + 1
        n = mod(i - 1, cut_dim) + 1 
        w_m = w[m]
        w_n = w[n]
        psi_m = v[m]
        psi_n = v[n]
        X_mn = inner(psi_m,Sz_D_op(psi_n,sites,j)) 
        L_mat[m,n] = sqrt(2*π*Gamma_BR_Ohmic(w_n-w_m,beta,gamma,Lambda))*X_mn 
    end 
    return L_mat
end

# function L_cutoff(cut_dim, w, v, beta, gamma, Lambda,j,sites)
#     """
#     w- energies, v - eigenstates MPS, i - physical site label 
#     """
#     L_mat = zeros(ComplexF64,(cut_dim,cut_dim))
#     @threads for i in 1:(cut_dim * cut_dim)
#         # Compute the values of m and n from i
#         m = div(i - 1, cut_dim) + 1
#         n = mod(i - 1, cut_dim) + 1 
#         w_m = w[m]
#         w_n = w[n]
#         psi_m = v[m]
#         psi_n = v[n]
#         X_mn = inner(psi_m,S_D_ES_op(psi_n,sites,2*j)) #2*j is the boson sites for physical site j 
#         L_mat[m,n] = sqrt(2*π*Gamma_BR_Ohmic(w_n-w_m,beta,gamma,Lambda))*X_mn 
#     end 
#     return L_mat 
# end



function Gamma_BR_Ohmic(omega, beta,gamma,Lambda) #real part of the correlator in the BR equation 
    if abs(omega)<1e-10
        return gamma/beta 
    elseif omega>0 
        return J_Ohm(gamma,omega,Lambda)*(n_B(abs(omega),beta)+1)
    else 
        return J_Ohm(gamma,abs(omega),Lambda)*n_B(abs(omega),beta)
    end
end 

function J_Ohm(gamma,omega,Lambda)
    #Ohmic spectral density 
    return gamma*omega*exp(-omega/Lambda)
end

function J_Brownian(gamma,Omega,lambda,omega)
    return 4*gamma*Omega^2*lambda^2*omega/((omega^2-Omega^2)^2+(2*π*gamma*Omega*omega)^2)
end

function Gamma_Brownian(lambda,gamma,beta,Omega,omega)
    if abs(omega)<1e-10
        return 4*gamma*lambda^2/(Omega^2*beta)
    elseif omega>0 
        return J_Brownian(gamma,Omega,lambda,omega)*(n_B(abs(omega),beta)+1)
    else
        return J_Brownian(gamma,Omega,lambda,abs(omega))*n_B(abs(omega),beta)
    end 
end

function Gamma_three_peak(J_0,omega,beta)
    ϵ=1e-5
    omega_IR = 1e-4
    if abs(omega)<1e-4 && omega<=0
        return abs(J_0(omega_IR)*n_B(omega_IR,beta))
    elseif abs(omega)<1e-4 && omega>0
        return abs(J_0(omega_IR)*(n_B(omega_IR,beta)+1))
    elseif omega>0 
        return J_0(omega)*(n_B(abs(omega),beta)+1)
    else 
        return J_0(abs(omega))*n_B(abs(omega),beta)
    end 
end

function n_B(omega,beta) 
    #Bose-Einstein distribution 
    return 1/(exp(beta*omega)-1)
end

function Lindblad_Liouvillian(w,rho_in,dim,L_jump_array,LL_array,N) 
    rho_out = zeros(ComplexF64,(dim,dim))
    # Run a parallel loop using Threads.@threads
    @threads for i in 1:(dim * dim)
        # Compute the values of m and n from i
        m = div(i - 1, dim) + 1
        n = mod(i - 1, dim) + 1
        w_m = w[m]
        w_n = w[n]
        rho_out[m,n] += (-1.0im)*(w_m-w_n)*rho_in[m,n]    
    end
    #dissipator at 1,... N 

    for a in eachindex(L_jump_array)
        L_jump_op = L_jump_array[a]
        LL = LL_array[a]
        rho_out += ((-0.5)*(LL*rho_in+rho_in*LL)+ L_jump_op*rho_in*L_jump_op')
    end 
    # sum_prob = ComplexF64(0.0)
    # for i in 1:dim-1
    #     sum_prob += rho_in[i,i]
    # end 
    # rho_out[dim,dim] = sum_prob
    return rho_out
end


function Lindblad_Liouvillian_Super_Op(w,rho_vec,dim,L_jump_array,LL_array,beta_array,N)
    rho_mat = reshape(rho_vec,(dim,dim))
    Lrho_mat = Lindblad_Liouvillian(w,rho_mat,dim,L_jump_array,LL_array,N)
    Lrho_vec = vec(Lrho_mat)
    return Lrho_vec
end

function Lindblad_Liouvillian!(rho_out, w, rho_in, dim, L_jump_array, LL_array, N, tmp)
    # @assert size(rho_out,1)==dim && size(rho_out,2)==dim
    # @assert size(rho_in,1)==dim  && size(rho_in,2)==dim
    # @assert size(tmp,1)==dim     && size(tmp,2)==dim

    # --- Hamiltonian (diagonal) part: -i (D*rho - rho*D) with D=diag(w)
    @inbounds @simd for m in 1:dim
        w_m = w[m]
        @simd for n in 1:dim
            rho_out[m,n] = (-1im) * (w_m - w[n]) * rho_in[m,n]
        end
    end

    # --- Dissipator sum_a [ L ρ L' - 1/2(LL ρ + ρ LL) ]
    @inbounds for a in eachindex(L_jump_array)
        L  = L_jump_array[a]
        LL = LL_array[a]

        # tmp := L * rho_in
        mul!(tmp, L, rho_in)                     # tmp = L * rho

        # rho_out += tmp * L'
        mul!(rho_out, tmp, adjoint(L), one(ComplexF64), one(ComplexF64))

        # tmp := LL * rho_in ; rho_out += (-1/2) * tmp
        mul!(tmp, LL, rho_in)                    # tmp = LL * rho
        @. rho_out += (-0.5) * tmp

        # tmp := rho_in * LL ; rho_out += (-1/2) * tmp
        mul!(tmp, rho_in, LL)                    # tmp = rho * LL
        @. rho_out += (-0.5) * tmp
    end

    return rho_out
end

"""
    Lindblad_Liouvillian_Super_Op!(Lrho_vec, w, rho_vec, dim, L_jump_array, LL_array, beta_array, N, tmp)

Matrix-free, in-place action on vec(rho). `beta_array` unused here, kept for signature compatibility.
"""
function Lindblad_Liouvillian_Super_Op!(Lrho_vec, w, rho_vec, dim, L_jump_array, LL_array, beta_array, N, tmp)
    @assert length(Lrho_vec) == dim*dim
    @assert length(rho_vec)  == dim*dim

    ρin   = reshape(rho_vec,  dim, dim)
    ρout  = reshape(Lrho_vec, dim, dim)

    Lindblad_Liouvillian!(ρout, w, ρin, dim, L_jump_array, LL_array, N, tmp)
    return Lrho_vec
end


function mean_energy(rho_SS_mat_eigen,new_cut_dim,w)
    energy = zero(Float64)
    for i in 1:new_cut_dim
        energy += real(rho_SS_mat_eigen[i,i])*real(w[i])
    end 
    return energy 
end

function random_density_matrix(w,T,dim::Int)
    rho = zeros(ComplexF64,(dim,dim))
    for a in 1:dim 
        rho[a,a] = exp(-w[a]/T)
    end 
    return rho ./ tr(rho)
end

function heat_current_LB(w,rho_in,dim,L_jump_op,LL,m_energy,print_Drho::Bool=false)
    Drho = Lindblad_Dissipator(w,rho_in,dim,L_jump_op,LL)
    # println("Drho")
    # println(Drho)
    # println("-"^20)
    current = 0.0 
    gs_energy =w[1]
    if print_Drho == true 
        println("----Drho diagonal element------")
    end 

    for a in 1:dim
        Drho_diag = Drho[a,a]
        # println(Drho_diag)
        E_diff = w[a]-m_energy 
        if print_Drho == true 
            println(Drho_diag)
            println(E_diff)
        end 
        current += real(E_diff*Drho_diag)
    end 
    return current*151.9295
    #convert to real time scale convert meV^{-1} to sec 
end


function Lindblad_Dissipator(w,rho_in,dim,L_jump_op,LL)
    rho_out = zeros(ComplexF64,(dim,dim))
    #dissipator 
    rho_out =(-0.5*(LL*rho_in+rho_in*LL)+ L_jump_op*rho_in*L_jump_op')   
    return rho_out
end

function compute_current_bond(N,current_site)
    current_bond = zeros(Float64,N-1)
    for n in eachindex(current_bond)
        # current_bond
        current = 0.0
        for m in n+1:N 
            current += current_site[m]
        end 
        current_bond[n] = current 
    end 
    return current_bond 
end

function compute_current_bond_SSM(N,Lx,Ly,current_site)
    current_site_x = zeros(Float64,Lx)
    for n_idx in eachindex(current_site)
        n = n_idx -1
        x,y = idx_sep(n,Lx,Ly)
        x_idx = x+1 
        current_site_x[x_idx] += current_site[n_idx]
    end 
    current_bond_x =  compute_current_bond(Lx,current_site_x)
    return current_bond_x
end

function Arpack_ED(H_eff::Function, dim::Int, nev::Int; tol::Float64=1e-6,IsReal::Bool=false)
#ncv=50, maxiter=100 used for finding 10 states of 12 sites 
#default ncv = 2*nev +1 
"""
Diagonalize a Hermitian matrix using ARPACK.

Parameters:
- `H_eff::Function`: A function representing the Hermitian matrix, which takes a vector and returns the matrix-vector product.
- `dim::Int`: Dimension of the matrix.
- `nev::Int`: Number of eigenvalues and eigenvectors to compute.
- `v0::Array{ComplexF64}` (optional): Initial guess vector. If `nothing`, a random complex vector will be used.
- `tol::Float64` (optional): Tolerance for convergence. Default is `1e-8`.
- `maxiter::Int` (optional): Maximum number of iterations. Default is `1000`.
- `ncv::Int` (optional): Number of basis vectors to use in the subspace. Default is `40`.

Returns:
- `w::Vector{Float64}`: Real eigenvalues sorted in ascending order.
- `v::Matrix{ComplexF64}`: Corresponding eigenvectors as columns.
"""
    # Create the linear map for the matrix-vector product
    if IsReal==false
        H_op = LinearMap{ComplexF64}(H_eff, dim; ishermitian=true)
    else 
        H_op = LinearMap{Float64}(H_eff, dim; issymmetric = true)
    end 

    # Call ARPACK to compute eigenvalues and eigenvectors
    # w, v = Arpack.eigs(H_op; nev=nev, which=:SR, tol=tol, ncv=ncv, maxiter=maxiter, v0=v0)
    w, v = Arpack.eigs(H_op; nev=nev, which=:SR, tol=tol,ncv=2*nev+40,maxiter=3000)
    eigenvalues = real(w)
    return eigenvalues, v
end

function small_ED(H_eff::Function, dim::Int)
    # Define the Hamiltonian as a LinearMap
    H_op = LinearMap{ComplexF64}(H_eff, dim; ishermitian=true)
    H_dense = Matrix(H_op)
    # Diagonalize the Hamiltonian
    evals, evecs = eigen(H_dense)

    return evals, evecs
end

function idx_2d(x,y,Lx)
    return x+ Lx*y    
end

function idx_sep(n,Lx,Ly)
    y, x = divrem(n, Lx)       # q = y,   r = x
    return x,y
end

function H_SSM(J1,J2,hz,Lx,Ly,N,dim,psi_in)
    psi_out=zeros(ComplexF64,dim)
    @threads for a_index in eachindex(psi_in)
        a= a_index -1 
        #horizontal J 
        for j in 0:Ly-1 
            for i in 0:Lx-2
                idx1 = idx_2d(i,j,Lx)
                idx2 = idx_2d(i+1,j,Lx)
                if bit_Value(a,idx1) == bit_Value(a,idx2)
                    psi_out[a_index] += 0.25*J1*psi_in[a_index]
                else 
                    psi_out[a_index] -= 0.25*J1*psi_in[a_index]
                end 
                b = flip(a,idx1,idx2)
                b_index = b+1 
                if bit_Value(b,idx1) != bit_Value(b,idx2)
                    psi_out[a_index] += 0.5*J1*psi_in[b_index]
                end 
            end 
        end 
        #vertical J 
        for i in 0:Lx-1 
            for j in 0:Ly-1 
                idx1 = idx_2d(i,j,Lx)
                idx2 = idx_2d(i,(j+1)%Ly,Lx)
                if bit_Value(a,idx1) == bit_Value(a,idx2)
                    psi_out[a_index] += 0.25*J1*psi_in[a_index]
                else 
                    psi_out[a_index] -= 0.25*J1*psi_in[a_index]
                end 
                b = flip(a,idx1,idx2)
                b_index = b+1 
                if bit_Value(b,idx1) != bit_Value(b,idx2)
                    psi_out[a_index] += 0.5*J1*psi_in[b_index]
                end 
            end 
        end 
        #J2 second nearest neighbour,even index 
        for j in 0:2:Ly-2
            for i in 1:2:Lx-1
                idx1 = idx_2d(i,j,Lx)
                idx2 = idx_2d(i-1,(j+1)%Ly,Lx)
                if bit_Value(a,idx1) == bit_Value(a,idx2)
                    psi_out[a_index] += 0.25*J2*psi_in[a_index]
                else 
                    psi_out[a_index] -= 0.25*J2*psi_in[a_index]
                end 
                b = flip(a,idx1,idx2)
                b_index = b+1 
                if bit_Value(b,idx1) != bit_Value(b,idx2)
                    psi_out[a_index] += 0.5*J2*psi_in[b_index]
                end 
            end 
        end 
        for j in 1:2:Ly-1 
            for i in 1:2:Lx-2 # OBC on x direction 
                idx1 = idx_2d(i,j,Lx)
                idx2 = idx_2d(i+1,(j+1)%Ly,Lx)
                if bit_Value(a,idx1) == bit_Value(a,idx2)
                    psi_out[a_index] += 0.25*J2*psi_in[a_index]
                else 
                    psi_out[a_index] -= 0.25*J2*psi_in[a_index]
                end 
                b = flip(a,idx1,idx2)
                b_index = b+1 
                if bit_Value(b,idx1) != bit_Value(b,idx2)
                    psi_out[a_index] += 0.5*J2*psi_in[b_index]
                end 
            end 
        end
        #magnetic field on hz 
        for i in 0:N-1 
            if bit_Value(a,i) ==1 
                psi_out[a_index] += 0.5*hz*psi_in[a_index]
            else 
                psi_out[a_index] -= 0.5*hz*psi_in[a_index]
            end 
        end  
    end 
    return psi_out
end

function H_Ising(J,hx,hz,N,dim,psi_in)
    psi_out = zeros(ComplexF64,dim)
    @threads for a_index in eachindex(psi_in)
        a = a_index -1 
        #Jz 
        for i in 0:N-2
            j = i+1 
            if bit_Value(a,i) == bit_Value(a,j)
                psi_out[a_index] += 0.25*J*psi_in[a_index]
            else 
                psi_out[a_index] -= 0.25*J*psi_in[a_index]
            end 
        end 
        #hx and hz 
        for i in 0:N-1
            #hz 
            if bit_Value(a,i) ==1 
                psi_out[a_index] += 0.5*hz*psi_in[a_index]
            else 
                psi_out[a_index] -= 0.5*hz*psi_in[a_index]
            end 
            #hx 
            b = flip_1(a,i)
            b_index = b+1 
            psi_out[a_index]+= 0.5*hx*psi_in[b_index]
        end 
    end 
    return psi_out
end

function H_Ising_XY(Jz,Jxy,hx,hy,hz,N,dim,psi_in)
    psi_out = zeros(ComplexF64,dim)
    @threads for a_index in eachindex(psi_in)
        a = a_index -1 
        #Jxy
        for i in 0:N-1
            j = (i+1)%N  
            b = flip(a,i,j)
            b_index = b+1 
            if bit_Value(b,i) != bit_Value(b,j)
                psi_out[a_index] += 0.5*Jxy*psi_in[b_index]
            end 

            if bit_Value(a,i) == bit_Value(a,j)
                psi_out[a_index] += 0.25*Jz*psi_in[a_index]
            else 
                psi_out[a_index] -= 0.25*Jz*psi_in[a_index]
            end
        end 
        #hx 
        for i in 0:N-1
            #hx 
            b = flip_1(a,i)
            b_index = b+1 
            psi_out[a_index]+= 0.5*hx*psi_in[b_index]
        end 
        #hy 
        for i in 0:N-1
            b = flip_1(a,i)
            b_index = b+1 
            if bit_Value(b,i) ==1 
                psi_out[a_index] += (0.5im)*hy*psi_in[b_index]
            else 
                psi_out[a_index] -= (0.5im)*hy*psi_in[b_index]
            end 
        end
        #hz 
        for i in 0:N-1
            if bit_Value(a,i) ==1 
                psi_out[a_index] += 0.5*hz*psi_in[a_index]
            else 
                psi_out[a_index] -= 0.5*hz*psi_in[a_index]
            end 
        end 
        
    end 
    return psi_out
end


function H_Heisenberg(J,hx,N,dim,psi_in)
    psi_out = zeros(ComplexF64,dim)
    @threads for a_index in eachindex(psi_in)
        a = a_index -1 
        #J_Heisenberg 
        for i in 0:N-2
            j = i+1 
            if bit_Value(a,i) == bit_Value(a,j)
                psi_out[a_index] += 0.25*J*psi_in[a_index]
            else 
                psi_out[a_index] -= 0.25*J*psi_in[a_index]
            end 
            b = flip(a,i,j)
            b_index = b+1 
            if bit_Value(b,i) != bit_Value(b,j)
                psi_out[a_index] += 0.5*J*psi_in[b_index]
            end 
        end 
        #hx 
        for i in 0:N-1
            #hx 
            b = flip_1(a,i)
            b_index = b+1 
            psi_out[a_index]+= 0.5*hx*psi_in[b_index]
        end 
    end 
    return psi_out 
end

function H_XY(J,hx,hz,N,dim,psi_in)
    psi_out = zeros(ComplexF64,dim)
    @threads for a_index in eachindex(psi_in)
        a = a_index -1 
        #J_Heisenberg 
        for i in 0:N-2
            j = i+1 
            # if bit_Value(a,i) == bit_Value(a,j)
            #     psi_out[a_index] += 0.25*J*psi_in[a_index]
            # else 
            #     psi_out[a_index] -= 0.25*J*psi_in[a_index]
            # end 
            b = flip(a,i,j)
            b_index = b+1 
            if bit_Value(b,i) != bit_Value(b,j)
                psi_out[a_index] += 0.5*J*psi_in[b_index]
            end 
        end 
        #hx 
        for i in 0:N-1
            #hx 
            b = flip_1(a,i)
            b_index = b+1 
            psi_out[a_index]+= 0.5*hx*psi_in[b_index]
            #hz 
            if bit_Value(a,i) ==1 
                psi_out[a_index] += 0.5*hz*psi_in[a_index]
            else 
                psi_out[a_index] -= 0.5*hz*psi_in[a_index]
            end 
        end 
    end 
    return psi_out 
end

function H_Kitaev(Kx,Ky,hx,hy,N,dim,psi_in)
    psi_out = zeros(ComplexF64,dim)
    @threads for a_index in eachindex(psi_in)
        a = a_index -1 
        #Kitaev chain 
        for i in 0:N-2
            j = i+1 
            if i%2==0 
                #Kx interaction 
                b = flip(a,i,j)
                b_index = b+1 
                psi_out[a_index] += 0.25*Kx*psi_in[b_index]
            else 
                b = flip(a,i,j)
                b_index = b+1 
                if bit_Value(b,i) == bit_Value(b,j)
                    psi_out[a_index] -= 0.25*Ky*psi_in[b_index]
                else 
                    psi_out[a_index] += 0.25*Ky*psi_in[b_index]
                end 
            end 
        end 
        #field 
        for i in 0:N-1
            #hx 
            b = flip_1(a,i)
            b_index = b+1 
            psi_out[a_index]+= 0.5*hx*psi_in[b_index]
            #hy 
            if bit_Value(b,i) ==1 
                psi_out[a_index] += (0.5im)*hy*psi_in[b_index]
            else 
                psi_out[a_index] += (-0.5im)*hy*psi_in[b_index]
            end 
        end 
    end 
    return psi_out
end


function H_KJ(K,J,hz,N,dim,psi_in)
    psi_out = zeros(ComplexF64,dim)
    Kx = K 
    Ky = K 
    @threads for a_index in eachindex(psi_in)
        a = a_index -1 
        #Kitaev chain 
        for i in 0:N-1
            j = (i+1)%N 
            #Heisenberg interaction 
            b = flip(a,i,j)
            b_index = b+1 
            if bit_Value(a,i) == bit_Value(a,j)
                psi_out[a_index] += 0.25*J*psi_in[a_index]
            else 
                psi_out[a_index] += (-0.25)*J*psi_in[a_index]
            end 

            if bit_Value(b,i) != bit_Value(b,j)
                psi_out[a_index] += 0.5*J*psi_in[b_index]
            end 

            #Kitaev interaction 
            if i%2==0 
                #Kx interaction 
                psi_out[a_index] += 0.25*Kx*psi_in[b_index]
            else 
                if bit_Value(b,i) == bit_Value(b,j)
                    psi_out[a_index] -= 0.25*Ky*psi_in[b_index]
                else 
                    psi_out[a_index] += 0.25*Ky*psi_in[b_index]
                end 
            end 
        end 
        #field 
        for i in 0:N-1
            #hx 
            # b = flip_1(a,i)
            # b_index = b+1 
            # psi_out[a_index]+= 0.5*hx*psi_in[b_index]
            # #hy 
            # if bit_Value(b,i) ==1 
            #     psi_out[a_index] += (0.5im)*hy*psi_in[b_index]
            # else 
            #     psi_out[a_index] += (-0.5im)*hy*psi_in[b_index]
            # end 
            #hz 
            if bit_Value(a,i) ==1 
                psi_out[a_index] -= (0.5)*hz*psi_in[a_index]
            else 
                psi_out[a_index] += (0.5)*hz*psi_in[a_index]
            end 
        end 
    end 
    return psi_out
end

function H_XXZ(Jx,Jz,hx,hz,N,dim,psi_in)
    psi_out = zeros(ComplexF64,dim)
    @threads for a_index in eachindex(psi_in)
        a = a_index -1 
        #J_Heisenberg 
        for i in 0:N-2
            j = i+1 
            if bit_Value(a,i) == bit_Value(a,j)
                psi_out[a_index] += 0.25*Jz*psi_in[a_index]
            else 
                psi_out[a_index] -= 0.25*Jz*psi_in[a_index]
            end 
            b = flip(a,i,j)
            b_index = b+1 
            if bit_Value(b,i) != bit_Value(b,j)
                psi_out[a_index] += 0.5*Jx*psi_in[b_index]
            end 
        end 
        #magnetic field 
        for i in 0:N-1
            #hx 
            b = flip_1(a,i)
            b_index = b+1 
            psi_out[a_index]+= 0.5*hx*psi_in[b_index]
            #hz 
            if bit_Value(a,i) ==1 
                psi_out[a_index] += 0.5*hz*psi_in[a_index]
            else 
                psi_out[a_index] -= 0.5*hz*psi_in[a_index]
            end 
        end 
    end 
    return psi_out 
    
end

function H_Dimerized_XXZ(J, delta, epsilon, hz, N, dim, psi_in)
    # Args:
    # J:       Base coupling scale (J_xy)
    # delta:   Dimerization strength (0.2 recommended)
    # epsilon: XXZ Anisotropy (formerly Delta, 2.0 or 3.0 recommended)
    # hz:      Longitudinal magnetic field
    
    psi_out = zeros(ComplexF64, dim)
    
    # 使用 @threads 并行计算矩阵乘法
    Threads.@threads for a_index in eachindex(psi_in)
        a = a_index - 1  # 0-based index for bit operations
        
        # --- 1. Interaction Terms (Dimerized XXZ) ---
        for i in 0:N-1
            j = (i + 1)%N  
            
            # [关键修改] Dimerization Logic
            # 根据 i 是偶数还是奇数，决定强键还是弱键
            # i=0 (strong), i=1 (weak), i=2 (strong)...
            if i % 2 == 0
                J_bond = J * (1.0 + delta)
            else
                J_bond = J * (1.0 - delta)
            end
            
            # [A] Diagonal Term: epsilon * Sz * Sz
            # 系数: J_bond * epsilon * 0.25
            if bit_Value(a, i) == bit_Value(a, j)
                # Parallel spins: energy +
                psi_out[a_index] += 0.25 * J_bond * epsilon * psi_in[a_index]
            else 
                # Anti-parallel spins: energy -
                psi_out[a_index] -= 0.25 * J_bond * epsilon * psi_in[a_index]
            end 
            
            # [B] Off-Diagonal Term: 0.5 * (S+S- + S-S+) = SxSx + SySy
            # 只有当两个自旋反向时 (01 或 10)，交换它们才有效
            b = flip(a, i, j)  # 交换第 i 和 j 位的自旋
            if bit_Value(b, i) != bit_Value(b, j)
                b_index = b + 1 
                # 系数: 0.5 * J_bond (注意这里没有 epsilon)
                psi_out[a_index] += 0.5 * J_bond * psi_in[b_index]
            end 
        end 
        
        # --- 2. Magnetic Field Term (Longitudinal hz) ---
        for i in 0:N-1
            # H = - hz * sum(Sz)
            # 如果自旋向上 (1), 能量降低 (-0.5 * hz)
            # 如果自旋向下 (0), 能量升高 (+0.5 * hz)
            if bit_Value(a, i) == 1 
                psi_out[a_index] -= 0.5 * hz * psi_in[a_index]
            else 
                psi_out[a_index] += 0.5 * hz * psi_in[a_index]
            end 
        end 
    end 
    
    return psi_out 
end


function H_Delta(J1,J2,hx,hz,N,dim,psi_in)
    psi_out = zeros(ComplexF64,dim)
    @threads for a_index in eachindex(psi_in)
        a = a_index -1 
        #J_Heisenberg 
        for i in 0:N-2
            j = i+1 
            if bit_Value(a,i) == bit_Value(a,j)
                psi_out[a_index] += 0.25*J1*psi_in[a_index]
            else 
                psi_out[a_index] -= 0.25*J1*psi_in[a_index]
            end 
            b = flip(a,i,j)
            b_index = b+1 
            if bit_Value(b,i) != bit_Value(b,j)
                psi_out[a_index] += 0.5*J1*psi_in[b_index]
            end 
        end 
        #J2 
        for i in 0:N-3
            if i%2 ==0 
                j = i+2 
                if bit_Value(a,i) == bit_Value(a,j)
                    psi_out[a_index] += 0.25*J2*psi_in[a_index]
                else 
                    psi_out[a_index] -= 0.25*J2*psi_in[a_index]
                end 
                b = flip(a,i,j)
                b_index = b+1 
                if bit_Value(b,i) != bit_Value(b,j)
                    psi_out[a_index] += 0.5*J2*psi_in[b_index]
                end 
            end 
        end 
        #magnetic field 
        for i in 0:N-1
            #hx 
            b = flip_1(a,i)
            b_index = b+1 
            psi_out[a_index]+= 0.5*hx*psi_in[b_index]
            #hz 
            if bit_Value(a,i) ==1 
                psi_out[a_index] += 0.5*hz*psi_in[a_index]
            else 
                psi_out[a_index] -= 0.5*hz*psi_in[a_index]
            end 
        end 
    end 
    return psi_out 
end

"""
    load_interpolator(filepath::String)

Reads a CSV file with two columns: omega and J(omega).
Returns a function J_interp(omega_query) that gives the interpolated J(omega).
"""
function load_interpolator(filepath::String)
    data = CSV.read(filepath, DataFrame)
    
    # Extract omega and J(omega) columns
    omega = data[:, 1]
    J = data[:, 2]
    
    # Ensure omega is sorted for interpolation
    if !issorted(omega)
        p = sortperm(omega)
        omega = omega[p]
        J = J[p]
    end

    # Interpolation with zero-padding outside the range
    itp = extrapolate(interpolate((omega,), J, Gridded(Linear())), 0.0)

    return x -> itp(x)
end


function H_Ising_ES(N,M,dim,J,hx,hz,lambda,Omega,psi_in)
    #Sz Sz with x direction of magnetic field 
    #transverse field ising model 

    psi_out = zeros(ComplexF64,dim)
    @threads for a_index in eachindex(psi_in)
        a= a_index -1 
        p,s = state_sep(a,N)
        #magnetic field  
        for i in 0:N-1 
            if bit_Value(s,i) ==1 
                psi_out[a_index] += 0.5*hz*psi_in[a_index]
            else 
                psi_out[a_index] -= 0.5*hz*psi_in[a_index]
            end 
            s1 = flip_1(s,i)
            b = state_label(p,s1,N)
            b_index = b+1 
            psi_out[a_index] += 0.5*hx*psi_in[b_index]
        end 

        #J term Sz Sz 
        for i in 0:N-2
            j = (i+1)%N 
            if bit_Value(s,i)==bit_Value(s,j)
                psi_out[a_index] += 0.25*J*psi_in[a_index]
            else 
                psi_out[a_index] -= 0.25*J*psi_in[a_index]
            end 
        end 

        #lambda and Omega term 
        for i in 0:N-1 
            np_i = p_num_phonon(p,i,M)
            psi_out[a_index] += Omega*np_i*psi_in[a_index]
            if np_i >0 
                p2 = p_annihilate_1(p,i,M)
                s2 = flip_1(s,i)
                b2 = state_label(p2,s2,N)
                b2_index = b2+1 
                # psi_out[a_index] += (Float64(bit_Value(s2,i)-0.5))*0.5*lambda*sqrt(np_i)*psi_in[b2_index]
                psi_out[a_index] += 0.5*lambda*sqrt(np_i)*psi_in[b2_index]
            end 

            if np_i<M-1 
                p3= p_create_1(p,i,M)
                s3 = flip_1(s,i)

                b3 = state_label(p3,s3,N)
                b3_index = b3+1 
                # psi_out[a_index] += (Float64(bit_Value(s3,i)-0.5))*0.5*lambda*sqrt(np_i+1)*psi_in[b3_index]
                psi_out[a_index] += 0.5*lambda*sqrt(np_i+1)*psi_in[b3_index]
            end 
        end 
    end 
    return psi_out
end


function H_Ising_ES_Sz(N,M,dim,J,hx,hz,lambda,Omega,psi_in)
    #Sz Sz with x direction of magnetic field 
    #transverse field ising model 

    psi_out = zeros(ComplexF64,dim)
    @threads for a_index in eachindex(psi_in)
        a= a_index -1 
        p,s = state_sep(a,N)
        #magnetic field  
        for i in 0:N-1 
            if bit_Value(s,i) ==1 
                psi_out[a_index] += 0.5*hz*psi_in[a_index]
            else 
                psi_out[a_index] -= 0.5*hz*psi_in[a_index]
            end 
            s1 = flip_1(s,i)
            b = state_label(p,s1,N)
            b_index = b+1 
            psi_out[a_index] += 0.5*hx*psi_in[b_index]
        end 

        #J term Sz Sz 
        for i in 0:N-2
            j = (i+1)%N 
            if bit_Value(s,i)==bit_Value(s,j)
                psi_out[a_index] += 0.25*J*psi_in[a_index]
            else 
                psi_out[a_index] -= 0.25*J*psi_in[a_index]
            end 
        end 

        #lambda and Omega term 
        for i in 0:N-1 
            np_i = p_num_phonon(p,i,M)
            psi_out[a_index] += Omega*np_i*psi_in[a_index]
            if np_i >0 
                p2 = p_annihilate_1(p,i,M)
                # s2 = flip_1(s,i)
                s2 = s 
                b2 = state_label(p2,s2,N)
                b2_index = b2+1 
                # psi_out[a_index] += (Float64(bit_Value(s2,i)-0.5))*0.5*lambda*sqrt(np_i)*psi_in[b2_index]
                if bit_Value(s2,i) ==1 
                    psi_out[a_index] += 0.5*lambda*sqrt(np_i)*psi_in[b2_index]
                else 
                    psi_out[a_index] -= 0.5*lambda*sqrt(np_i)*psi_in[b2_index]
                end 
            end 

            if np_i<M-1 
                p3= p_create_1(p,i,M)
                # s3 = flip_1(s,i)
                s3=s
                b3 = state_label(p3,s3,N)
                b3_index = b3+1 
                # psi_out[a_index] += (Float64(bit_Value(s3,i)-0.5))*0.5*lambda*sqrt(np_i+1)*psi_in[b3_index]
                if bit_Value(s3,i) ==1 
                    psi_out[a_index] += 0.5*lambda*sqrt(np_i+1)*psi_in[b3_index]
                else 
                    psi_out[a_index] -= 0.5*lambda*sqrt(np_i+1)*psi_in[b3_index]
                end 
            end 
        end 
    end 
    return psi_out
end



function H_Heisenberg_ES(N,M,dim,J,hx,lambda,Omega,psi_in)
    #Sz Sz with x direction of magnetic field 
    #transverse field ising model 

    psi_out = zeros(ComplexF64,dim)
    @threads for a_index in eachindex(psi_in)
        a= a_index -1 
        p,s = state_sep(a,N)
        #magnetic field  
        for i in 0:N-1 
            # if bit_Value(s,i) ==1 
            #     psi_out[a_index] += 0.5*hz*psi_in[a_index]
            # else 
            #     psi_out[a_index] -= 0.5*hz*psi_in[a_index]
            # end 
            s1 = flip_1(s,i)
            b = state_label(p,s1,N)
            b_index = b+1 
            psi_out[a_index] += 0.5*hx*psi_in[b_index]
        end 

        #J term S ⋅S 
        for i in 0:N-2
            j = (i+1)%N 
            if bit_Value(s,i)==bit_Value(s,j)
                psi_out[a_index] += 0.25*J*psi_in[a_index]
            else 
                psi_out[a_index] -= 0.25*J*psi_in[a_index]
            end 
            s1 = flip(s,i,j)
            b_index = state_label(p,s1,N)+1 
            if bit_Value(s1,i)!= bit_Value(s1,j)
                psi_out[a_index] += 0.5*psi_in[b_index]
            end 
        end 

        #lambda and Omega term 
        for i in 0:N-1 
            np_i = p_num_phonon(p,i,M)
            psi_out[a_index] += Omega*np_i*psi_in[a_index]
            if np_i >0 
                p2 = p_annihilate_1(p,i,M)
                s2 = flip_1(s,i)
                b2 = state_label(p2,s2,N)
                b2_index = b2+1 
                # psi_out[a_index] += (Float64(bit_Value(s2,i)-0.5))*0.5*lambda*sqrt(np_i)*psi_in[b2_index]
                psi_out[a_index] += 0.5*lambda*sqrt(np_i)*psi_in[b2_index]
            end 

            if np_i<M-1 
                p3= p_create_1(p,i,M)
                s3 = flip_1(s,i)

                b3 = state_label(p3,s3,N)
                b3_index = b3+1 
                # psi_out[a_index] += (Float64(bit_Value(s3,i)-0.5))*0.5*lambda*sqrt(np_i+1)*psi_in[b3_index]
                psi_out[a_index] += 0.5*lambda*sqrt(np_i+1)*psi_in[b3_index]
            end 
        end 
    end 
    return psi_out
end

function H_XY_ES(N,M,dim,J,hx,lambda,Omega,psi_in)
    #Sz Sz with x direction of magnetic field 
    #transverse field ising model 

    psi_out = zeros(ComplexF64,dim)
    @threads for a_index in eachindex(psi_in)
        a= a_index -1 
        p,s = state_sep(a,N)
        #magnetic field  
        for i in 0:N-1 
            # if bit_Value(s,i) ==1 
            #     psi_out[a_index] += 0.5*hz*psi_in[a_index]
            # else 
            #     psi_out[a_index] -= 0.5*hz*psi_in[a_index]
            # end 
            s1 = flip_1(s,i)
            b = state_label(p,s1,N)
            b_index = b+1 
            psi_out[a_index] += 0.5*hx*psi_in[b_index]
        end 

        #J term S ⋅S 
        for i in 0:N-2
            j = (i+1)%N 
            # if bit_Value(s,i)==bit_Value(s,j)
            #     psi_out[a_index] += 0.25*J*psi_in[a_index]
            # else 
            #     psi_out[a_index] -= 0.25*J*psi_in[a_index]
            # end 
            s1 = flip(s,i,j)
            b_index = state_label(p,s1,N)+1 
            if bit_Value(s1,i)!= bit_Value(s1,j)
                psi_out[a_index] += 0.5*psi_in[b_index]
            end 
        end 

        #lambda and Omega term 
        for i in 0:N-1 
            np_i = p_num_phonon(p,i,M)
            psi_out[a_index] += Omega*np_i*psi_in[a_index]
            if np_i >0 
                p2 = p_annihilate_1(p,i,M)
                s2 = flip_1(s,i)
                b2 = state_label(p2,s2,N)
                b2_index = b2+1 
                # psi_out[a_index] += (Float64(bit_Value(s2,i)-0.5))*0.5*lambda*sqrt(np_i)*psi_in[b2_index]
                psi_out[a_index] += 0.5*lambda*sqrt(np_i)*psi_in[b2_index]
            end 

            if np_i<M-1 
                p3= p_create_1(p,i,M)
                s3 = flip_1(s,i)

                b3 = state_label(p3,s3,N)
                b3_index = b3+1 
                # psi_out[a_index] += (Float64(bit_Value(s3,i)-0.5))*0.5*lambda*sqrt(np_i+1)*psi_in[b3_index]
                psi_out[a_index] += 0.5*lambda*sqrt(np_i+1)*psi_in[b3_index]
            end 
        end 
    end 
    return psi_out
end


function state_label(p::Int,s::Int,N::Int) #p is the phonon state, s is the spin state 
    return p*2^N+ s 
end

function state_sep(a::Int, N::Int) #seperate the state s, into two pairs p,s 
    p = a÷(2^N) 
    s = a%(2^N)
    return p,s 
end

#phonon tool box 

function p_create_1(p::Int,i::Int,M::Int) #M - cutoff of the phonon space 
    return p+M^i 
end

function p_annihilate_1(p::Int,i::Int,M::Int)
    return p- M^i 
end 


function p_num_phonon(p::Int,i::Int,M::Int)
    # Perform repeated division to isolate the i-th digit
    for _ in 1:i
        p = div(p, M)
    end
    # Return the i-th digit
    return p % M
end

function mag_finite_T(w,v,N,dim,T)
    mag_x = 0.0 
    for i in eachindex(w)
        psi_i = v[:,i]
        E_i = w[i]
        mag_x += exp(-w[i]/T)
    end 
end

function magx_spin(N,dim,psi_in)
    magx = 0.0 
    for i in 1:N 
        magx += 2*real(dot(psi_in,Sx_op_spin(psi_in,dim,i)))
    end 
    return magx/N 
end


function magz_spin(N,dim,psi_in)
    magz = 0.0 
    for i in 1:N 
        magz += 2*real(dot(psi_in,Sz_op_spin(psi_in,dim,i))) 
    end 
    return magz/N
end

function mag_xy_spin(N,dim,psi_in)
    mag = 0.0 
    for i in 1:N
        mag += sqrt(2)*real(dot(psi_in,Sx_op_spin(psi_in,dim,i)+ Sy_op_spin(psi_in,dim,i)))
    end 
    return mag/N 
end

function magx_finite_T(N,dim,w,v,T)
    magx = 0.0 
    Z = 0.0 
    for i in eachindex(w)
        Zi = exp(-w[i]/T)
        magx += magx_spin(N,dim,v[:,i])*Zi
        Z += Zi 
    end 
    return magx/Z
end

function magz_finite_T(N,dim,w,v,T)
    magz = 0.0 
    Z = 0.0 
    for i in eachindex(w)
        magz += magz_spin(N,dim,v[:,i])*exp(-w[i]/T)
        Z += exp(-w[i]/T)
    end 
    return magz/Z
end



function mag_xy_finite_T(N,dim,w,v,T)
    magz = 0.0 
    Z = 0.0 
    for i in eachindex(w)
        magz += mag_xy_spin(N,dim,v[:,i])*exp(-w[i]/T)
        Z += exp(-w[i]/T)
    end 
    return magz/Z
end


function load_spec(spec_dir,eig_dir, hz_target::Real; tol=1e-3)

    # folder = abspath(folder)
    # spec_dir = joinpath(folder, "spectrum")
    # eig_dir  = joinpath(folder, "eigenvectors")

    # ── scan for matching spectrum file ────────────────────────────────────
    candidates = String[]
    for f in readdir(spec_dir)
        if occursin(r"^spec_.*\.dat$", f)
            m = match(r"spec_\d+_([0-9eE.+-]+)_([0-9eE.+-]+)\.dat", f)
            m === nothing && continue
            hz_file = parse(Float64, m.captures[1])
            abs(hz_file - hz_target) ≤ tol && push!(candidates, f)
        end
    end

    length(candidates) == 0 &&
        error("No spectrum file with hz ≈ $(hz_target) found in $spec_dir")
    length(candidates) > 1  &&
        error("Multiple files match hz ≈ $(hz_target): $(candidates)")

    spec_file = joinpath(spec_dir, candidates[1])
    println(@printf("→ Using spectrum file  : %s", basename(spec_file)))

    # eigenvector file has the same “middle” of the name
    eig_file = joinpath(eig_dir,
               replace(basename(spec_file), "spec_" => "eig_", ".dat" => ".jls"))
    isfile(eig_file) ||
        error("Spectrum found but eigenvector file is missing:\n $eig_file")
    println(@printf("→ Using eigenvec file  : %s", basename(eig_file)))

    # ── parse spectrum file ────────────────────────────────────────────────
    lines = filter(!isempty, readlines(spec_file))
    hdr   = first(filter(l -> !startswith(l, "#"), lines))
    _, hz, _, magz, magz0 = parse.(Float64, split(hdr))

    # energies start after marker
    en_start = findfirst(==("# Energies"), lines)
    en_lines = lines[(en_start === nothing ? 2 : en_start + 1):end]
    w = parse.(Float64, filter(l -> !startswith(l, "#"), en_lines))

    # ── read eigenvectors ──────────────────────────────────────────────────
    # v = readdlm(eig_file,ComplexF64)
    # v = readdlm(eig_file, '\t', ComplexF64) 
    # @load eig_file v
    v = open(deserialize, eig_file, "r")

    @printf("   hz      = %.12g\n   magz(T) = %.12g\n   magz(0) = %.12g\n",
            hz, magz, magz0)
    return w, v
end