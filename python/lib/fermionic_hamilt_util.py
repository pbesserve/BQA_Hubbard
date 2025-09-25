#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import math
from itertools import product

def compute_mode_energies_TB_hamilt(t, N, d):
    r"""Computes the energies of the modes and eigenvalues of a tight binding 
    Hamiltonian :math:`H_{\mathrm{TB}} = -t \sum \limits_{\langle i, j 
    \rangle \in E, \sigma} (c^{\dagger}_{i\sigma}c_{j\sigma} + \mathrm{h.c.})`
    comprising N sites in each direction, with periodic boundary conditions.

    Args:
        t (float): hopping 
        N (int): number of sites in each direction
        d (int): dimension of regular lattice (hypercubic)
        
    Returns:
        eps_ks (list): list of mode energies
    """
    
    k_comps_1d = [2*np.pi*n/N for n in range(1, N+1)]
    eps_ks = []
    for k_comps in product(k_comps_1d, repeat=d):
        eps_k = -2*t*sum([np.cos(x) for x in list(k_comps)])
        if N==2:
            eps_k /= 2 # avoids double counting
        eps_ks.append(eps_k)
        
    eps_ks *= 2 # accounts for spin degeneracy
    
    return eps_ks

def compute_spectrum_TB_hamilt(t, N, d):
    r"""Computes the energies of the modes and eigenvalues of a tight binding Hamiltonian 
    :math:`H_{\mathrm{TB}} = -t \sum \limits_{\langle i, j \rangle \in E, \sigma} 
    (c^{\dagger}_{i\sigma}c_{j\sigma}  + \mathrm{h.c.})`comprising N sites in each direction, 
    with periodic boundary conditions.

    WARNING: Exponential scaling with N.
    
    Args:
        t (float): hopping 
        N (int): number of sites in each direction
        d (int): dimension of regular lattice (hypercubic)
        
    Returns:
        eps_ks (list): list of mode energies
        TB_analytical_spectrum (list): list of sorted eigenvalues 
    """
    eps_ks = compute_mode_energies_TB_hamilt(t, N, d)
    
    TB_analytical_spectrum = []
    
    for mode_occupations in product([0, 1], repeat=len(eps_ks)):
        eigenval = sum([occ*eps for occ, eps in zip(mode_occupations, eps_ks)])
        TB_analytical_spectrum.append(eigenval)
    
    TB_analytical_spectrum.sort()
    
    return eps_ks, TB_analytical_spectrum


def compute_spectrum_atomic_hamilt(U, mu, N, d):
    r"""Computes the eigenvalues of an atomic Hamiltonian
    :math:`H_{\mathrm{atomic}} = \sum \limits_{i} ( U n_{i\uparrow} n_{i\downarrow} - 
    \mu (n_{i\uparrow} + n_{i\downarrow}))`
    
    Args:
        U (float): onsite interaction energy
        mu (float): chemical potential
        N (int): number of sites in each direction
        d (int): dimension of regular lattice (hypercubic)

    Returns:
        atomic_analytical_spectrum (list): list of sorted eigenvalues
    """
    one_site_eigenvalues = [0, -mu, -mu, U- 2*mu]
    Nsites = N**d
    atomic_analytical_spectrum = []

    if mu!=0:
        for draw in product(one_site_eigenvalues, repeat=Nsites):
            #print('Compt for atomic ev computation:', compt)
            atomic_analytical_spectrum.append((sum(draw)))
        
    else:
        for k in range(Nsites + 1): # loop through sites
            mult = math.comb(Nsites, k)*(3**(Nsites - k))
            atomic_analytical_spectrum += [k*U]*mult
        
    atomic_analytical_spectrum.sort()

    return atomic_analytical_spectrum


