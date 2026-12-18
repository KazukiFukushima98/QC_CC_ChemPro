"""Gurobi applied to the problem discretized by Eq. 8 with lambda = 1000, for the 14 conditions of CQM (Section 4.2; Table S7 of the
Supporting Information):
  constraint: min sum_i (c_i x_i^2 + f_i y_i)  subject to  sum_i alpha_i x_i y_i >= d
  penalty:    min Eq. 9
x_i = u k_i, s = u k_s, u = U / (2^n - 1), with integers k_i and k_s in [0, 2^n - 1]. MIPGap 0, tolerances 10^-9, five runs per condition.
The returned points are evaluated in exact arithmetic, and the value of Eq. 9 is compared with the exact minimum (hobo_minimum.py).

usage: python gurobi_discretized.py
output: results/gurobi_discretized.csv
"""
import os
import statistics
import time

import gurobipy as gp
import pandas as pd
from gurobipy import GRB

from hobo_minimum import D, U, Eq9
from problem import RESULTS, success

LAM, REPS, TIME_LIMIT = 1000, 5, 600
CONDITIONS = [(R, n) for R in (2, 3, 4, 6) for n in (10, 20, 30)] + [(5, 10), (5, 30)]


def solve_penalty(P):
    """demand as the penalty term of Eq. 9 (integer k, x = u k, z = y x with big-M constraints)"""
    R, u = P.R, float(P.u)
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.NumericFocus = 3
    m.Params.IntFeasTol = 1e-9
    m.Params.FeasibilityTol = 1e-9
    m.Params.OptimalityTol = 1e-9
    m.Params.MIPGap = 0.0
    m.Params.MIPGapAbs = 0.0
    m.Params.TimeLimit = TIME_LIMIT
    k = m.addVars(R, vtype=GRB.INTEGER, lb=0, ub=P.N)
    ks = m.addVar(vtype=GRB.INTEGER, lb=0, ub=P.N)
    y = m.addVars(R, vtype=GRB.BINARY)
    x = m.addVars(R, lb=0, ub=float(U))
    z = m.addVars(R, lb=0, ub=float(U))
    for r in range(R):
        m.addConstr(x[r] == u * k[r])
        m.addConstr(z[r] <= float(U) * y[r])
        m.addConstr(z[r] <= x[r])
        m.addConstr(z[r] >= x[r] - float(U) * (1 - y[r]))
    res = float(D) - gp.quicksum(float(P.a[r]) * z[r] for r in range(R)) + u * ks
    m.setObjective(gp.quicksum(float(P.c[r]) * x[r] * x[r] + float(P.f[r]) * y[r] for r in range(R))
                   + float(P.lam) * res * res, GRB.MINIMIZE)
    t0 = time.time()
    m.optimize()
    dt = time.time() - t0
    if m.SolCount == 0:
        return dict(g_status=m.Status, g_time_s=dt)
    A = [r for r in range(R) if y[r].X > 0.5]
    kk = [int(round(k[r].X)) if r in A else 0 for r in range(R)]   # k of an unselected reactor only adds cost
    kss = int(round(ks.X))
    return dict(g_status=m.Status, g_time_s=dt, g_obj=m.ObjVal, g_bound=m.ObjBound, g_A=A, g_k=kk, g_ks=kss,
                g_E_exact=P.energy(A, kk, kss))


def solve_constraint(P):
    """demand as a constraint; same variables as in solve_penalty without the slack variable"""
    R, u = P.R, float(P.u)
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.NumericFocus = 3
    m.Params.IntFeasTol = 1e-9
    m.Params.FeasibilityTol = 1e-9
    m.Params.OptimalityTol = 1e-9
    m.Params.MIPGap = 0.0
    m.Params.MIPGapAbs = 0.0
    m.Params.TimeLimit = TIME_LIMIT
    k = m.addVars(R, vtype=GRB.INTEGER, lb=0, ub=P.N)
    y = m.addVars(R, vtype=GRB.BINARY)
    x = m.addVars(R, lb=0, ub=float(U))
    z = m.addVars(R, lb=0, ub=float(U))
    for r in range(R):
        m.addConstr(x[r] == u * k[r])
        m.addConstr(z[r] <= float(U) * y[r])
        m.addConstr(z[r] <= x[r])
        m.addConstr(z[r] >= x[r] - float(U) * (1 - y[r]))
    m.addConstr(gp.quicksum(float(P.a[r]) * z[r] for r in range(R)) >= float(D))
    m.setObjective(gp.quicksum(float(P.c[r]) * x[r] * x[r] + float(P.f[r]) * y[r] for r in range(R)), GRB.MINIMIZE)
    t0 = time.time()
    m.optimize()
    dt = time.time() - t0
    if m.SolCount == 0:
        return dict(g_status=m.Status, g_time_s=dt)
    A = [r for r in range(R) if y[r].X > 0.5]
    kk = [int(round(k[r].X)) if r in A else 0 for r in range(R)]   # k of an unselected reactor only adds cost
    return dict(g_status=m.Status, g_time_s=dt, g_obj=m.ObjVal, g_bound=m.ObjBound, g_A=A, g_k=kk)


def exact_point(P, A, k):
    """cost and total output of a point in exact arithmetic"""
    obj = sum(P.c[r] * (P.u * k[r]) ** 2 for r in range(P.R)) + sum(P.f[r] for r in A)
    prod = sum(P.a[r] * P.u * k[r] for r in A)
    return obj, prod


if __name__ == "__main__":
    rows = []
    for R, n in CONDITIONS:
        P = Eq9(R, n, LAM)
        for form, solver in (("constraint", solve_constraint), ("penalty", solve_penalty)):
            runs = [solver(P) for _ in range(REPS)]
            g = runs[0]
            A, k = g["g_A"], g["g_k"]
            obj, prod = (float(v) for v in exact_point(P, A, k))
            row = {"R": R, "n": n, "demand_as": form, "status": g["g_status"], "median_time_s": statistics.median(r["g_time_s"] for r in runs), "runs": REPS,
                   "y": "".join("1" if r in A else "0" for r in range(R)), "obj": obj, "prod": prod, "success": success(obj, prod),
                   "same_point_in_all_runs": all(r["g_A"] == A and r["g_k"] == k for r in runs)}
            if form == "penalty":
                E = P.energy(A, k, g["g_ks"])
                row.update(energy=float(E), energy_minus_E_min=float(E - P.solve()[0]))
            rows.append(row)
            print(row, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "gurobi_discretized.csv"), index=False)
