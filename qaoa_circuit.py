"""Circuit size of one QAOA layer for the HOBO with lambda = 1000, R = 2-6, n = 10, 20, 30 (Section 3.5; Table S8 of the Supporting Information).

The HOBO is expanded in Pauli-Z operators, q = (1 - Z)/2. Each term is implemented as in Eq. 6 (variables in index order), so that the first
and the last qubit of a term take part in 2 CNOT gates and every other qubit in 4. The number of CNOT layers is the largest number of CNOT
gates acting on one qubit. Terms with coefficients below 10^-12 in absolute value are excluded.
output: results/qaoa_circuit.csv
"""
import itertools
import os

import numpy as np
import pandas as pd

from hobo_builder import ReactorHOBO
from problem import RESULTS


def ising_terms(poly):
    """{qubits: coefficient} of the expansion q = (1 - Z)/2"""
    ising = {}
    for mono, c in poly.items():
        k = len(mono); sc = c / 2 ** k
        for r in range(k + 1):
            for S in itertools.combinations(mono, r):
                key = tuple(sorted(S)); ising[key] = ising.get(key, 0.0) + sc * (-1) ** r
    return {k: v for k, v in ising.items() if abs(v) >= 1e-12}


def cnots_per_qubit(terms, nvar):
    use = np.zeros(nvar, dtype=np.int64)
    for idx in terms:
        if len(idx) >= 2:
            for pos, q in enumerate(idx):
                use[q] += 2 if pos in (0, len(idx) - 1) else 4
    return use


if __name__ == "__main__":
    rows = []
    for R in range(2, 7):
        for n in (10, 20, 30):
            m = ReactorHOBO(R, n, 1000)
            use = cnots_per_qubit(ising_terms(m.poly), m.nvar)
            rows.append(dict(R=R, n=n, qubits=m.nvar, most_used_qubit=m.names[int(np.argmax(use))], CNOTs_on_most_used_qubit=int(use.max())))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "qaoa_circuit.csv"), index=False)
