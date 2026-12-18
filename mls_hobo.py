"""MLS (hobotan MIKASAmpler, T_num = 50,000) applied to the HOBO (Sections 3.2 and 4.1-4.2).

usage: python mls_hobo.py CPU|GPU R_LIST N_LIST LAMBDA_LIST SHOTS_LIST [--double]
  e.g. python mls_hobo.py GPU 2,4 10,20 1000 5,10,20,30,50,75,100,150,200
--double: coefficients in double precision (Section C of the Supporting Information; used on the CPU).
One call of the sampler per condition and number of shots. Conditions already in the output file are skipped.
output: results/mls_hobo_<device>_<precision>_runs.csv     one row per call: time and number of successful solutions
        results/mls_hobo_<device>_<precision>_samples.csv  every distinct solution of every call
"""
import itertools
import json
import os
import sys
import time

import pandas as pd
from hobotan import sampler

from hobo_builder import ReactorHOBO, to_hobotan
from problem import RESULTS, success

T_NUM = 50000


def append(path, rows):
    pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--double"]
    prec = "double" if "--double" in sys.argv else "single"
    mode = args[0]
    Rs, ns = ([int(v) for v in a.split(",")] for a in args[1:3])
    lams, shots_list = [float(v) for v in args[3].split(",")], [int(v) for v in args[4].split(",")]
    device = "cuda:0" if mode == "GPU" else "cpu"
    f_runs, f_samples = (os.path.join(RESULTS, f"mls_hobo_{mode}_{prec}_{k}.csv") for k in ("runs", "samples"))
    done = set()
    if os.path.exists(f_runs):
        d = pd.read_csv(f_runs)
        done = set(zip(d["R"], d["n"], d["lambda"], d["shots"]))
    solver = sampler.MIKASAmpler(mode=mode, verbose=0)
    for R, n, lam in itertools.product(Rs, ns, lams):
        m = ReactorHOBO(R, n, lam)
        hobo, _ = to_hobotan(m.poly, m.names, device, "float64" if prec == "double" else "float32")
        for shots in shots_list:
            if (R, n, lam, shots) in done:
                continue
            t0 = time.time()
            res = solver.run(hobo, shots=shots, T_num=T_NUM)
            dt = time.time() - t0
            cond = {"device": mode, "R": R, "n": n, "lambda": lam, "shots": shots}
            samples = []
            for sol, _, count in res:
                bits = [int(sol[nm]) for nm in m.names]
                s = m.decode(bits)                                       # re-evaluated in double precision
                samples.append({**cond, "count": count, "energy": s["energy"], "obj": s["obj"], "prod": s["prod"], "y": "".join(map(str, s["y"])),
                                "x": json.dumps([round(float(v), 6) for v in s["x"]]), "bits": "".join(map(str, bits))})
            k1, k10 = (sum(s["count"] * success(s["obj"], s["prod"], eps) for s in samples) for eps in (0.01, 0.10))
            append(f_runs, [{**cond, "time_s": dt, "successes": k1, "successes_tolerance10": k10}])
            append(f_samples, samples)
            print(f"{mode} R={R} n={n} lambda={lam:g} shots={shots}: {dt:.1f} s, {k1} successful", flush=True)
            time.sleep(2)
