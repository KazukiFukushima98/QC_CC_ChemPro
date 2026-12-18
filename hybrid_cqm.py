"""CQM solver of the D-Wave hybrid solver service (Sections 3.2 and 4.1-4.2). The problem has the binary variables y_i and the bits of x_i (Eq. 8),
the objective sum_i (c_i x_i^2 + f_i y_i), and the demand sum_i alpha_i x_i y_i >= d as an inequality constraint (no slack variable, no penalty term).

usage: python hybrid_cqm.py R N RUNS        time limit: minimum of the solver (5 s)
This uses solver time of your Leap account. The token is read from ~/.dwave_token or from the file given by DWAVE_TOKEN_FILE.
output: results/hybrid_cqm_runs.csv (rows are appended)
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from amplify import LeapHybridCQMSamplerClient, Model, VariableGenerator, greater_equal, solve

from problem import D, RESULTS, U, case, success

OUT = os.path.join(RESULTS, "hybrid_cqm_runs.csv")


def build(R, n):
    c, f, a = (np.array(v) for v in case(R))
    w = U / (2 ** n - 1)
    gen = VariableGenerator()
    y = gen.array("Binary", R)
    q = gen.array("Binary", (R, n))
    x = [w * sum((2 ** k) * q[i, k] for k in range(n)) for i in range(R)]
    obj = sum(float(c[i]) * x[i] * x[i] + float(f[i]) * y[i] for i in range(R))
    demand = greater_equal(sum(float(a[i]) * x[i] * y[i] for i in range(R)), D)
    return Model(obj, demand), y, q, (c, f, a, w)


if __name__ == "__main__":
    R, n, runs = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    model, y, q, (c, f, a, w) = build(R, n)
    cl = LeapHybridCQMSamplerClient()
    with open(os.path.expanduser(os.environ.get("DWAVE_TOKEN_FILE", "~/.dwave_token"))) as fh:
        cl.token = fh.read().strip()
    for _ in range(runs):
        t0 = time.time()
        res = solve(model, cl, filter_solution=False)
        elapsed = time.time() - t0
        info = getattr(res.client_result, "info", {}) or {}
        best = res.best
        yv = np.array([int(round(best.values[v])) for v in y])
        qv = np.array([[int(round(best.values[q[i, k]])) for k in range(n)] for i in range(R)])
        x = w * (qv @ (2 ** np.arange(n)))
        obj, prod = float(np.sum(c * x ** 2) + np.sum(f * yv)), float(np.sum(a * x * yv))
        row = {"R": R, "n": n, "run_time_s": info.get("run_time", np.nan) * 1e-6, "qpu_access_time_s": info.get("qpu_access_time", np.nan) * 1e-6,
               "elapsed_time_s": elapsed, "obj": obj, "prod": prod, "y": "".join(map(str, yv)), "x": json.dumps([round(float(v), 6) for v in x]),
               "success": success(obj, prod), "date": time.strftime("%Y-%m-%d %H:%M:%S")}
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        print(row, flush=True)
