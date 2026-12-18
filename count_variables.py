"""Number of variables of the HOBO and of the QUBO (Amplify, Ishikawa-KZFD), and number of terms of the HOBO, for R = 2-6 and n = 4-30
with lambda = 1000 (Table S1 of the Supporting Information).
output: results/variables.csv"""
import os

import pandas as pd

from hobo_builder import ReactorHOBO, to_qubo
from problem import RESULTS

rows = []
for R in range(2, 7):
    for n in range(4, 31):
        m = ReactorHOBO(R, n, 1000)
        rows.append(dict(R=R, n=n, variables_HOBO=m.nvar, terms_HOBO=len(m.poly), variables_QUBO=to_qubo(m)[1]))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "variables.csv"), index=False)
