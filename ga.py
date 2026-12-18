"""GA (DEAP) applied to the original MINLP with the demand as a penalty term (Sections 3.2 and 4.1-4.2).
Objective: sum_i (c_i x_i^2 + f_i y_i) + lambda max(0, d - sum_i alpha_i x_i y_i)^2; population 300, 300 generations (fixed).

usage: python ga.py [R_LIST] [LAMBDA] [RUNS]     defaults: R = 2-6, lambda = 1000, 100 runs
output: results/ga_runs.csv
"""
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
from deap import base, creator, tools

from problem import D, RESULTS, U, case, success

GENS, POP, CXPB, MUTPB = 300, 300, 0.7, 0.2

creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)


def make_toolbox(R, lam):
    c, f, a = (np.array(v) for v in case(R))
    tb = base.Toolbox()
    tb.register("individual", lambda: creator.Individual(
        [random.uniform(0, U) for _ in range(R)] + [random.randint(0, 1) for _ in range(R)]))
    tb.register("population", tools.initRepeat, list, tb.individual)

    def evaluate(ind):
        x = np.clip(np.array(ind[:R], float), 0, U)
        y = np.array(ind[R:], float)
        obj = float(c @ x ** 2 + f @ y)
        viol = max(0.0, D - float((a * y) @ x))
        return obj + lam * viol ** 2,

    def mate(i1, i2):
        for k in range(R):
            if random.random() < 0.5:
                g = 2.0 * random.random() - 0.5
                i1[k], i2[k] = (1 - g) * i1[k] + g * i2[k], g * i1[k] + (1 - g) * i2[k]
        for k in range(R, 2 * R):
            if random.random() < 0.5:
                i1[k], i2[k] = i2[k], i1[k]
        return i1, i2

    def mutate(ind, indpb=0.2, sigma=2.0):
        for k in range(R):
            if random.random() < indpb:
                ind[k] = min(U, max(0.0, ind[k] + random.gauss(0, sigma)))
        for k in range(R, 2 * R):
            if random.random() < indpb:
                ind[k] = 1 - ind[k]
        return ind,

    tb.register("evaluate", evaluate)
    tb.register("mate", mate)
    tb.register("mutate", mutate)
    tb.register("select", tools.selTournament, tournsize=3)
    return tb, (c, f, a)


def run_ga(tb):
    pop = tb.population(n=POP)
    hof = tools.HallOfFame(1)
    for ind, fit in zip(pop, map(tb.evaluate, pop)):
        ind.fitness.values = fit
    hof.update(pop)
    for gen in range(1, GENS + 1):
        off = list(map(tb.clone, tb.select(pop, len(pop))))
        for c1, c2 in zip(off[::2], off[1::2]):
            if random.random() < CXPB:
                tb.mate(c1, c2)
                del c1.fitness.values
                del c2.fitness.values
        for mu in off:
            if random.random() < MUTPB:
                tb.mutate(mu)
                del mu.fitness.values
        inv = [i for i in off if not i.fitness.valid]
        for ind, fit in zip(inv, map(tb.evaluate, inv)):
            ind.fitness.values = fit
        pop[:] = off
        hof.update(pop)
    return hof[0]


if __name__ == "__main__":
    a_ = sys.argv[1:]
    Rs = [int(v) for v in a_[0].split(",")] if len(a_) > 0 else list(range(2, 7))
    lam = float(a_[1]) if len(a_) > 1 else 1000.0
    runs = int(a_[2]) if len(a_) > 2 else 100
    rows = []
    for R in Rs:
        tb, (c, f, a) = make_toolbox(R, lam)
        for t in range(runs):
            t0 = time.time()
            best = run_ga(tb)
            dt = time.time() - t0
            x = np.clip(np.array(best[:R], float), 0, U)
            y = np.array([int(v) for v in best[R:]])
            obj, prod = float(c @ x ** 2 + f @ y), float((a * y) @ x)
            rows.append({"R": R, "lambda": lam, "run": t + 1, "time_s": dt, "obj": obj, "prod": prod, "y": "".join(map(str, y)),
                         "x": json.dumps([round(float(v), 6) for v in x]), "success": success(obj, prod), "success_tolerance10": success(obj, prod, 0.10)})
            pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "ga_runs.csv"), index=False)
        print(f"R={R}: {sum(r['success'] for r in rows if r['R'] == R)} successful of {runs}", flush=True)
