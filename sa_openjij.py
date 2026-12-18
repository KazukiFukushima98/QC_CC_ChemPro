"""SA (OpenJij SASampler, default temperature range) applied to the HOBO and to the QUBO (Sections 3.2, 4.1, and 4.2).
Environment: requirements_openjij.txt. The QUBOs are read from the files written by export_qubo.py.

usage: python sa_openjij.py HOBO [R_LIST] [N_LIST] [LAMBDA_LIST]     defaults: R = 2-6, n = 4-30, lambda = 1000
       python sa_openjij.py QUBO                                     R = 2 and 4, n = 10, lambda = 1000
640 reads per condition and number of sweeps (one call at each of 5-200 reads). The seed of each call is fixed by its condition.
output: results/sa_<HOBO|QUBO>_samples.csv (every distinct solution of every call; calls already in the file are skipped)
"""
import csv
import json
import os
import sys
import time
import zlib

import numpy as np
import openjij as oj

from hobo_builder import ReactorHOBO
from problem import RESULTS, success

THREADS = 24
READS = [5, 10, 20, 30, 50, 75, 100, 150, 200]
SWEEPS = {"HOBO": [10, 30, 100, 300, 1000, 3000, 10000], "QUBO": [10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000]}


def run(form, R, n, lam, J, m):
    """J: polynomial given to the solver (without the constant term); m: HOBO, whose variables are the first ones of J"""
    out = os.path.join(RESULTS, f"sa_{form}_samples.csv")
    done = set()
    if os.path.exists(out):
        with open(out) as fh:
            done = {(int(r["R"]), int(r["n"]), float(r["lambda"]), int(r["sweeps"]), int(r["reads"])) for r in csv.DictReader(fh)}
    for sweeps in SWEEPS[form]:
        total = 0
        for reads in READS:
            if (R, n, lam, sweeps, reads) in done:
                continue
            seed = zlib.crc32(f"{form} {R} {n} {lam:g} {sweeps} {reads}".encode())
            t0 = time.time()
            res = oj.SASampler().sample_hubo(J, vartype="BINARY", num_sweeps=sweeps, num_reads=reads, num_threads=THREADS, seed=seed)
            dt = time.time() - t0
            var = np.array(list(res.variables))
            keep = var < m.nvar
            counts = {}
            for s, occ in zip(res.record.sample, res.record.num_occurrences):
                bits = np.zeros(m.nvar, int)
                bits[var[keep]] = s[keep]
                key = "".join(map(str, bits))
                counts[key] = counts.get(key, 0) + int(occ)
            rows = []
            for key, count in counts.items():
                s = m.decode(np.array(list(key), int))
                ok = success(s["obj"], s["prod"])
                total += count * ok
                rows.append({"R": R, "n": n, "lambda": lam, "sweeps": sweeps, "reads": reads, "time_s": dt, "count": count, "energy": s["energy"], "obj": s["obj"],
                             "prod": s["prod"], "success": ok, "y": "".join(map(str, s["y"])), "bits": key})
            new = not os.path.exists(out)
            with open(out, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                if new:
                    w.writeheader()
                w.writerows(rows)
        print(f"{form} R={R} n={n} lambda={lam:g} sweeps={sweeps}: {total} successful", flush=True)


if __name__ == "__main__":
    form, a = sys.argv[1], sys.argv[2:]
    if form == "QUBO":
        for R in (2, 4):
            with open(os.path.join(RESULTS, f"qubo_R{R}_n10.json")) as fh:
                J = {tuple(k): v for k, v in json.load(fh)["terms"]}
            run("QUBO", R, 10, 1000.0, J, ReactorHOBO(R, 10, 1000))
    else:
        for lam in [float(v) for v in a[2].split(",")] if len(a) > 2 else [1000.0]:
            for R in [int(v) for v in a[0].split(",")] if len(a) > 0 else range(2, 7):
                for n in [int(v) for v in a[1].split(",")] if len(a) > 1 else range(4, 31):
                    m = ReactorHOBO(R, n, lam)
                    run("HOBO", R, n, lam, {k: v for k, v in m.poly.items() if len(k) > 0}, m)
