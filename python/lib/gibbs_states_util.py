#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np

def compute_point_general(beta, H_spectrum, N_traced_out_modes=0, return_density=True):    
    r"""
    Compute a point (S(/N), E(/N)) where S is the von-Neumann entropy,
    E the energy associated with Gibbs state at temperature beta
    relative to Hamiltonian H, and N the number of modes.
    
    This is a brute force approach, which requires the spectrum of the 
    full Hamiltonian.
    
    Args:
        beta (float): inverse temperature
        H_spectrum (list): eigenvalues of the Hamiltonian
        N_traced_out_modes (int): number of traced-out modes from the large system
        return_density (bool): whether to divide by the number of modes per the spectrum
    Returns:
        S (float): entropy (in base 2 log) (or S/N if return_density)
        E (float): energy (or E/N if return_density)
    """
    part_func = sum([np.exp(-beta*lambd) for lambd in H_spectrum]
                    )
    energy = sum([lambd*np.exp(-beta*lambd) for lambd in H_spectrum])/part_func # effect of traced-out 
                                                                                # modes cancel out in E
    entropy = beta*energy + np.log(part_func) + np.log(2)*int(N_traced_out_modes) # not in S!
    
    if return_density:
        # number of modes
        N = int(np.log2(len(H_spectrum))) + N_traced_out_modes    
        return entropy/np.log(2)/N, energy/N 
    
    else:
        return entropy/np.log(2), energy

def compute_point_kronecker_sum(beta, spectra, are_identical=False, return_density=True, verbose=False):
    r"""Compute a point (S(/N), E(/N)) where S is the von-Neumann entropy,
    E the energy associated with Gibbs state at temperature beta
    relative to a N-mode-Hamiltonian H which decomposes as a Kronecker sum
    ::math::`H = \bigoplus_j H_j`
    
    Args:
        beta (float): inverse temperature
        spectra (list of lists): spectra of the H_j
        are_identical (bool, optional): whether all individual spectra are the same
        (optional, defaults to False)
        return_density (bool): whether to divide by the number of modes per the spectra
        
    Returns:
        S/N (float): entropy density (in base 2 log)
        E/N (float): energy density
    """
    N = int(np.log2(len(spectra[0]))*len(spectra)) #assumes all spectra have the same length
    
    if are_identical:
        entropy, energy = compute_point_general(beta, spectra[0], return_density=False)
        n_sys = len(spectra)
        entropy *= n_sys
        energy *= n_sys
        
    else:
        entropy = 0
        energy = 0
        for spectrum in spectra:
            S_dens, E_dens = compute_point_general(beta, spectrum, return_density=False)
            entropy += S_dens
            energy += E_dens
        
    if verbose:
        print('energy=', energy)
        print('entropy=', entropy)
        
    if return_density:
            return entropy/N, energy/N
    else:
            return entropy, energy