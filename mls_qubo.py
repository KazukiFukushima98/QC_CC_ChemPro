"""MLS (hobotan MIKASAmpler, GPU) applied to the QUBO obtained from the HOBO, R = 2 and 4, n = 10, lambda = 1000
(Section 4.1; Table S4 of the Supporting Information). 640 solutions per QUBO (one call at each of 5-200 shots).

usage: python mls_qubo.py [T_NUM] [METHOD]     T_NUM: 50000 (default), 200000, 1000000; METHOD: IshikawaKZFD (default), Substitute
output: results/mls_qubo_<METHOD>_T<T_NUM>.csv (every distinct solution of every call)
"""
import os
import sys
import time

import pandas as pd
from hobotan import sampler

from hobo_builder import ReactorHOBO, to_hobotan, to_qubo
from problem import RESULTS, success

T_NUM = int(sys.argv[1]) if len(sys.argv) > 1 else 50000
METHOD = sys.argv[2] if len(sys.argv) > 2 else "IshikawaKZFD"
SHOTS = [5, 10, 20, 30, 50, 75, 100, 150, 200]

if __name__ == "__main__":
    solver = sampler.MIKASAmpler(mode="GPU", verbose=0)
    rows = []
    for R in (2, 4):
        m = ReactorHOBO(R, 10, 1000)
        poly, nvar = to_qubo(m, METHOD)
        names = [f"v{i}" for i in range(nvar)]
        qubo, _ = to_hobotan(poly, names, "cuda:0")
        for shots in SHOTS:
            t0 = time.time()
            res = solver.run(qubo, shots=shots, T_num=T_NUM)
            dt = time.time() - t0
            for sol, _, count in res:
                bits = [int(sol[nm]) for nm in names[:m.nvar]]           # variables of the HOBO
                s = m.decode(bits)
                rows.append(dict(R=R, variables=nvar, T_num=T_NUM, shots=shots, time_s=dt, count=count, obj=s["obj"], prod=s["prod"],
                                 success=success(s["obj"], s["prod"]), y="".join(map(str, s["y"])), bits="".join(map(str, bits))))
            time.sleep(2)
        k = sum(r["count"] for r in rows if r["R"] == R and r["success"])
        print(f"R={R} variables={nvar}: {k} successful of {sum(SHOTS)}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, f"mls_qubo_{METHOD}_T{T_NUM}.csv"), index=False)
