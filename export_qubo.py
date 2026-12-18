"""Write the QUBOs (Ishikawa-KZFD, R = 2 and 4, n = 10, lambda = 1000) for sa_openjij.py, which runs in an environment without Amplify.
output: results/qubo_R<R>_n10.json"""
import json
import os

from hobo_builder import ReactorHOBO, to_qubo
from problem import RESULTS

for R in (2, 4):
    poly, nvar = to_qubo(ReactorHOBO(R, 10, 1000))
    with open(os.path.join(RESULTS, f"qubo_R{R}_n10.json"), "w") as fh:
        json.dump(dict(nvar=nvar, terms=[[list(k), v] for k, v in poly.items() if len(k) > 0]), fh)
    print(f"R={R}: {nvar} variables")
