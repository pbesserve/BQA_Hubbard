#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 
import sys
import numpy as np
import matplotlib.pyplot as plt

from openfermion import fermi_hubbard
from openfermion.linalg.sparse_tools import eigenspectrum

from BQA_project.python.lib.fermionic_hamilt_util import compute_mode_energies_TB_hamilt
from BQA_project.python.lib.gibbs_states_util import compute_point_general, compute_point_kronecker_sum 


L = int(sys.argv[1]) # number of sites in each direction
U = float(sys.argv[2]) # Coulomb interaction (hopping t is taken as the energy unit)
half_filling = int(sys.argv[3]) # 0 or 1 -- we do either half-filling or mu=0

plot_individual_results = False

Nsites = L**2

diagonalize_hubbard = L<=2 
compute_LB2 = L<=7 

t = 1
mu = U/2*half_filling
d = 2
 
hub_ev = None
if diagonalize_hubbard:
    hub_hamilt = fermi_hubbard(L, L, tunneling=t, chemical_potential=mu, coulomb=U, periodic=True)
    hub_ev = eigenspectrum(hub_hamilt)

if compute_LB2:
    # Consider 1d fragments
    one_dim_hamilt = fermi_hubbard(1, L, tunneling=t, chemical_potential=mu/2, coulomb=U/2, periodic=True)
    one_dim_ev = eigenspectrum(one_dim_hamilt)

# Consider 2d plaquettes
# WARNING: spurious 1/2 coefficient in the parameters, compensated by *2 coefficient in calculation of the lower-bound
plaquette_hamilt = fermi_hubbard(2, 2, tunneling=t/2, chemical_potential=mu/4, coulomb=U/4, periodic=False) 
plaquette_ev = eigenspectrum(plaquette_hamilt)
n_plaquettes = L**2 

betas = [1e-5, 1e-4, 5e-4, 0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.5, 2, 3, 4, 5, 6, 6.5, 7, 8, 9, 10, 11, 12, 15, 50, 100, 150, 200, 500, 1000, 1e4, 1e5, 1e6]

entropy_densities_TB = []
energy_densities_TB = []

entropy_densities_atom = []
energy_densities_atom = []

if compute_LB2:
    entropy_densities_1d = []
    energy_densities_1d = []

if diagonalize_hubbard:
    entropy_densities_hub = []
    energy_densities_hub = []

entropy_densities_plaquette = []
energy_densities_plaquette = []
    
npts = len(betas)

n_hub_rows = 2*diagonalize_hubbard
n_one_dir_rows = 2*compute_LB2 
n_plaquette_rows = 2

# we get 7, 9 or 11 rows    
n_rows = 1 + 4 + n_hub_rows + n_one_dir_rows + n_plaquette_rows 
 
data_array = np.zeros((n_rows, npts))

# Compute mode energies
mode_energies = compute_mode_energies_TB_hamilt(t, L, d)

# Compute spectra of small systems
TB_spectra = [[0, eps_k] for eps_k in mode_energies]
atomic_spectra = [[0, -mu, -mu, U-2*mu] for _ in range(Nsites)]    

if compute_LB2:
    one_dir_spectra = [one_dim_ev for _ in range(L)]

for beta in betas:
    if diagonalize_hubbard:
        S_dens, E_dens = compute_point_general(beta, hub_ev)
        entropy_densities_hub.append(S_dens)
        energy_densities_hub.append(E_dens)
   
    S_dens, E_dens = compute_point_kronecker_sum(beta, TB_spectra)
    entropy_densities_TB.append(S_dens)
    energy_densities_TB.append(E_dens)

    S_dens, E_dens = compute_point_kronecker_sum(beta, atomic_spectra, are_identical=True)
    entropy_densities_atom.append(S_dens)
    energy_densities_atom.append(E_dens)
    
    if compute_LB2:
        S_dens, E_dens = compute_point_kronecker_sum(beta, one_dir_spectra, are_identical=True, verbose=False)
        entropy_densities_1d.append(S_dens)
        energy_densities_1d.append(E_dens)
    
    S_dens, E_dens = compute_point_general(beta, plaquette_ev)
    entropy_densities_plaquette.append(S_dens)
    energy_densities_plaquette.append(E_dens)
  
data_array[0, :] = betas

data_array[1, :] = entropy_densities_TB
data_array[2, :] = energy_densities_TB

data_array[3, :] = entropy_densities_atom
data_array[4, :] = energy_densities_atom

data_array[5, :] = entropy_densities_plaquette
data_array[6, :] = energy_densities_plaquette

if compute_LB2:
    data_array[7, :] = entropy_densities_1d
    data_array[8, :] = energy_densities_1d
    
if diagonalize_hubbard:
    data_array[9, :] = entropy_densities_hub
    data_array[10, :] = energy_densities_hub
    
data_path = '../data/' 
data_filename = data_path + 'U%.1f_%isites_mu%.2f.npy'%(U, Nsites, mu)

# Saving data
np.save(data_filename, data_array)

# Linear interpolation
entropy_grid = np.linspace(0, 1, 1000)
interp_atom = np.interp(entropy_grid, entropy_densities_atom[::-1], energy_densities_atom[::-1], left=min(energy_densities_atom))
interp_TB = np.interp(entropy_grid, entropy_densities_TB[::-1], energy_densities_TB[::-1], left=min(energy_densities_TB))

if compute_LB2: 
    interp_1d = np.interp(entropy_grid, entropy_densities_1d[::-1], energy_densities_1d[::-1], left=min(energy_densities_1d))

interp_plaquette = np.interp(entropy_grid, entropy_densities_plaquette[::-1], energy_densities_plaquette[::-1], left=min(energy_densities_plaquette))

if diagonalize_hubbard:
    interp_hub = np.interp(entropy_grid, entropy_densities_hub[::-1], energy_densities_hub[::-1])

lower_bound_1 = [interp_atom[i] + interp_TB[i] for i in range(len(entropy_grid))]
nan_filtered_lower_bound_1 = np.nan_to_num(lower_bound_1, nan=np.nanmin(lower_bound_1))

if compute_LB2:
    lower_bound_2 = [2*val for val in interp_1d] 
    nan_filtered_lower_bound_2 = np.nan_to_num(lower_bound_2, nan=np.nanmin(lower_bound_2))

# WARNING: the coeff should be 2, but turned to 4 to compensate for extra 1/2 coeff in parameters of FH in the simulation
lower_bound_3 = [4*val for val in interp_plaquette] 
nan_filtered_lower_bound_3 = np.nan_to_num(lower_bound_3, nan=np.nanmin(lower_bound_3))
    
if plot_individual_results:
    plot_path = '../plots/'
    prop_cycle = plt.rcParams['axes.prop_cycle']  # default plt colormap

    colors = prop_cycle.by_key()['color']

    plt.scatter(entropy_densities_atom, energy_densities_atom, marker='o', label='atomic part', color=colors[0])
    plt.plot(entropy_grid, interp_atom, color=colors[0], ls='dashed')

    plt.scatter(entropy_densities_TB, energy_densities_TB, marker='o', label='TB part', color=colors[1])
    plt.plot(entropy_grid, interp_TB, color=colors[1], ls='dashed')

    if diagonalize_hubbard:
        plt.scatter(entropy_densities_hub, energy_densities_hub, marker='o', label='Hubbard', color=colors[2])
        plt.plot(entropy_grid, interp_hub, color=colors[2], ls='dashed')

    plt.xlabel(r"$S(\rho)/N$")
    plt.ylabel(r"$\mathrm{Tr}(\rho H)/N$")

    plt.plot(entropy_grid, nan_filtered_lower_bound_1, color='black', label='Phenom.')
    if compute_LB2:
        plt.plot(entropy_grid, nan_filtered_lower_bound_2, color='brown', label='One-dim.')
    plt.plot(entropy_grid, nan_filtered_lower_bound_3, color='slategrey', label='Plaq.')

    plt.grid()
    plt.legend()

    plt.title('Gibbs states entropy density/energy density plot, \n square geometry with side size $L=%i, U/t=%.2f, \mu=%.2f$'%(L, U, mu))

    #file_name = plot_path + '2d_gibbs_states_E_S_diagram_%isites_U_%.2f_t_1_mu_%.2f_interpolation.pdf'%(Nsites, U, mu)
    #plt.savefig(file_name, bbox_inches='tight')