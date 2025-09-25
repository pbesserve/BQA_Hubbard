#!/usr/bin/env python3
# -*- coding: utf-8 -*-
 
import unittest
import numpy as np

from openfermion import fermi_hubbard
from openfermion.linalg.sparse_tools import eigenspectrum

from BQA_project.python.lib.fermionic_hamilt_util import compute_mode_energies_TB_hamilt
from BQA_project.python.lib.gibbs_states_util import compute_point_general, compute_point_kronecker_sum

N = 4
t = 1
U = 2
d = 1
mu = 0

hub_hamilt = fermi_hubbard(1, N, tunneling=t, chemical_potential=mu, coulomb=U, periodic=True)
atomic_hamilt = fermi_hubbard(1, N, tunneling=0, chemical_potential=mu, coulomb=U, periodic=True)
TB_hamilt = fermi_hubbard(1, N, tunneling=t, chemical_potential=0, coulomb=0, periodic=True)

hub_ev = eigenspectrum(hub_hamilt)   
atomic_ev = eigenspectrum(atomic_hamilt)
TB_ev = eigenspectrum(TB_hamilt)

class TestGibbsStatesUtil(unittest.TestCase):
        
    def test_general_high_T(self):
        beta = 1e-5
        S_dens, _ = compute_point_general(beta, hub_ev)
        self.assertAlmostEqual(S_dens, 1)
        
    def test_atomic_low_T(self):
        beta = 1e5
        S_dens, _ = compute_point_general(beta, atomic_ev)
        self.assertAlmostEqual(S_dens, np.log(3)/np.log(2)/2)
        
    def test_direct_sum_TB(self):
        beta = np.random.random()
        S_dens_ref, E_dens_ref = compute_point_general(beta, TB_ev)
        mode_energies = compute_mode_energies_TB_hamilt(t, N, d)
        spectra = [[0, eps_k] for eps_k in mode_energies]
        S_dens, E_dens = compute_point_kronecker_sum(beta, spectra)
        self.assertAlmostEqual(S_dens_ref, S_dens)
        self.assertAlmostEqual(E_dens_ref, E_dens)
        
    def test_direct_sum_atomic(self):
        beta = np.random.random()
        S_dens_ref, E_dens_ref = compute_point_general(beta, atomic_ev)
        spectra = [[0, -mu, -mu, U-2*mu] for _ in range(N)]
        S_dens, E_dens = compute_point_kronecker_sum(beta, spectra, are_identical=True)
        self.assertAlmostEqual(S_dens_ref, S_dens)
        self.assertAlmostEqual(E_dens_ref, E_dens)

        
if __name__=='__main__':
    unittest.main() 
