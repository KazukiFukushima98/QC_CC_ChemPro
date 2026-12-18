"""Gurobi applied to the original MINLP (Eq. 7), R = 2-6: optimal solution, median computation time of 20 runs, and the lowest cost of
every combination of reactors, from which the second-best combination is obtained (Sections 3.1, 3.3, and 4.1).

usage: python gurobi_minlp.py
output: results/gurobi_minlp.csv
"""
import itertools
import os
import time

import gurobipy as gp
import pandas as pd
from gurobipy import GRB

from problem import D, RESULTS, U, case

REPS = 20


def solve_full(R):
    c, f, a = case(R)
    m = gp.Model(); m.Params.OutputFlag = 0; m.Params.NonConvex = 2
    x = m.addVars(R, lb=0, ub=U); y = m.addVars(R, vtype=GRB.BINARY)
    m.setObjective(gp.quicksum(c[i] * x[i] * x[i] + f[i] * y[i] for i in range(R)), GRB.MINIMIZE)
    m.addConstr(gp.quicksum(a[i] * x[i] * y[i] for i in range(R)) >= D)
    t = time.time(); m.optimize(); dt = time.time() - t
    return m.ObjVal, [x[i].X for i in range(R)], [int(round(y[i].X)) for i in range(R)], dt


def solve_fixed(R, ysel):
    c, f, a = case(R)
    m = gp.Model(); m.Params.OutputFlag = 0
    x = m.addVars(R, lb=0, ub=U)
    m.setObjective(gp.quicksum(c[i] * x[i] * x[i] for i in range(R)) + sum(f[i] * ysel[i] for i in range(R)), GRB.MINIMIZE)
    m.addConstr(gp.quicksum(a[i] * ysel[i] * x[i] for i in range(R)) >= D)
    m.optimize()
    return m.ObjVal if m.Status == GRB.OPTIMAL else float("inf")


if __name__ == "__main__":
    rows = []
    for R in range(2, 7):
        res = [solve_full(R) for _ in range(REPS)]
        obj, x, y, _ = res[0]
        sets = sorted((solve_fixed(R, s), s) for s in itertools.product([0, 1], repeat=R))
        rows.append(dict(R=R, obj=obj, y="".join(map(str, y)), x=str([round(v, 6) for v in x]), median_time_s=sorted(r[3] for r in res)[REPS // 2], runs=REPS,
                         second_best_y="".join(map(str, sets[1][1])), second_best_obj=sets[1][0], second_best_gap_pct=(sets[1][0] / sets[0][0] - 1) * 100))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "gurobi_minlp.csv"), index=False)
