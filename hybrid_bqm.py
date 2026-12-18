"""BQM solver of the D-Wave hybrid solver service applied to the QUBO obtained from the HOBO (Sections 3.2 and 4.2).
Amplify converts the HOBO to the QUBO (Ishikawa-KZFD) when the problem is submitted.

usage: python hybrid_bqm.py query R_LIST N_LIST               number of variables of the QUBO and minimum time limit (no solver time is used)
       python hybrid_bqm.py run R N LAMBDA RUNS [TIME_LIMIT]   TIME_LIMIT in s; default: minimum time limit of the solver
"run" uses solver time of your Leap account. The token is read from ~/.dwave_token or from the file given by DWAVE_TOKEN_FILE.
output: results/hybrid_bqm_runs.csv (rows are appended)
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from amplify import AcceptableDegrees, LeapHybridSamplerClient, Model, VariableGenerator, solve

from hobo_builder import ReactorHOBO
from problem import RESULTS, success

OUT = os.path.join(RESULTS, "hybrid_bqm_runs.csv")


def client():
    c = LeapHybridSamplerClient()
    with open(os.path.expanduser(os.environ.get("DWAVE_TOKEN_FILE", "~/.dwave_token"))) as fh:
        c.token = fh.read().strip()
    return c


def build(R, n, lam):
    m = ReactorHOBO(R, n, lam)
    poly, q = m.to_amplify(VariableGenerator())
    model = Model(poly)
    im, _ = model.to_intermediate_model(AcceptableDegrees(objective={"Binary": "Quadratic"}))
    return m, q, model, len(im.variables)


def min_time(nvar):
    pts = np.array(client().properties["minimum_time_limit"], float)     # points (number of variables, s)
    return float(np.interp(nvar, pts[:, 0], pts[:, 1]))


if __name__ == "__main__":
    if sys.argv[1] == "query":
        for R in map(int, sys.argv[2].split(",")):
            for n in map(int, sys.argv[3].split(",")):
                nvar = build(R, n, 1000)[3]
                print(f"R={R} n={n}: {nvar} variables, minimum time limit {min_time(nvar):.2f} s")
    elif sys.argv[1] == "run":
        R, n, lam, runs = int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
        m, q, model, nvar = build(R, n, lam)
        limit, cl = min_time(nvar), client()
        if len(sys.argv) > 6:
            limit = max(limit, float(sys.argv[6]))
            cl.parameters.time_limit = limit
        for _ in range(runs):
            t0 = time.time()
            res = solve(model, cl)
            elapsed = time.time() - t0
            info = getattr(res.client_result, "info", {}) or {}
            s = m.decode(np.asarray(q.evaluate(res.best.values), int))
            row = {"R": R, "n": n, "lambda": lam, "variables": nvar, "time_limit_s": limit, "run_time_s": info.get("run_time", np.nan) * 1e-6,
                   "qpu_access_time_s": info.get("qpu_access_time", np.nan) * 1e-6, "elapsed_time_s": elapsed, "energy": s["energy"], "obj": s["obj"], "prod": s["prod"],
                   "y": "".join(map(str, s["y"])), "x": json.dumps([round(float(v), 6) for v in s["x"]]), "success": success(s["obj"], s["prod"]),
                   "date": time.strftime("%Y-%m-%d %H:%M:%S")}
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(row, flush=True)
