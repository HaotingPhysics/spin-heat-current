# Heat Current in AFM Dimerized Chain

This repository contains Julia code for computing **heat currents** in a spin chain using **exact diagonalization (ED)** and **linear-response theory (LRT)**. It also includes a **DMRG** reference implementation for checking ground-state properties and magnetization.

---

## 🗂️ Repository Structure

- `functions.jl` 
  - Shared utilities used by the other scripts (spin operators, spectral-density loading, eigenvalue routines, etc.).

- `AFM_chain/`
  - `ED.jl` — Perform exact diagonalization to compute eigenvalues/eigenvectors for the spin chain
  - `heat_current_response.jl` — Compute the heat current using linear-response theory and eigenstates from `ED.jl`.
  - `DMRG.jl` — Run a DMRG ground-state calculation (via `ITensorMPS`) for sanity checks / comparisons.
  - `heat_lrt_interp_parallel_.../` and `heat_lrt_interp_perp_.../` — Sample output directories containing computed bond currents for different parameter scans.

- `SD_data/`
  - Contains spectral density files (`smooth_j_ep_*.csv`) used by `heat_current_response.jl`.

---

## ✅ Main Workflow (Compute Heat Current)

### 1) Generate eigenvalues & eigenstates (Exact Diagonalization)

Run `AFM_chain/ED.jl` first. This creates two directories:
1. A `spectrum_...` folder containing `spec_*.dat` (energies + magnetization summary).
2. An `eigenvectors_...` folder containing `eig_*.jls` (serialized eigenstates).

### 2) Compute heat current (Linear Response)

Use the output directories from Step 1 as inputs. The script reads the spectrum/eigenvector files and a spectral density file from `SD_data/`.

This produces an output folder like `heat_lrt_interp_parallel_<date>_.../` with files such as:
- `bond_currents_hz_<hz>.txt` — per-bond heat current vs bond index.

---

## 🧪 DMRG Check (Optional)

`AFM_chain/DMRG.jl` is a small DMRG reference to compute the ground-state energy and magnetization per site. It is useful for sanity checks.

The output is written to a folder like `DMRG_spectrum_<date>_N10_eps1.0_delta0.2/`.

---

## 📦 Dependencies

This project is written in **Julia** and uses the following packages (as seen in the scripts):
- `DelimitedFiles` (standard library)
- `LinearAlgebra` (standard library)
- `Base.Threads` (standard library)
- `Arpack`
- `LinearMaps`
- `CSV`
- `Interpolations`
- `DataFrames`
- `QuadGK`
- `Serialization` (standard library)
- `ITensorMPS` (for `DMRG.jl`)

---

## 🔎 Notes

- The core physics logic lives in `functions.jl` (operator construction, spectral loading, current computation helpers).
- The scripts are written to be run from `AFM_chain/`.
- Output folders are named with timestamps to avoid overwriting previous runs.

---

