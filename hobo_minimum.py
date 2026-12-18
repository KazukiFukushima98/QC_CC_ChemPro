"""Exact minimum E_min of Eq. 9 over the grid points, for R = 2-6, n = 4-30, and lambda = 10^2-10^5 (Section 3.1).

    E = sum_i c_i x_i^2 + sum_i f_i y_i + lam (d - sum_i alpha_i y_i x_i + s)^2
    x_i = u k_i,  s = u k_s,  u = U / (2^n - 1),  k_i, k_s integers in [0, 2^n - 1],  y_i in {0, 1}

Method (exact fractions, no tolerances):
  1. For each set A of selected reactors, a lower bound
         LB_A = sum_{i in A} f_i + lam d^2 / (1 + lam S_A),   S_A = sum_{i in A} alpha_i^2 / c_i
     = the minimum when x and s are continuous (x >= 0 without upper bound, s >= 0).
  2. The sets are taken in increasing order of LB_A. For each set, the minimum over the integers is found by branch and bound on k_i
     (one k_i is fixed at a time; the rest is bounded by the same formula). The search stops when the next LB_A is larger than the best
     value found. The result is the global minimum over all 2^(R + (R+1) n) bit strings.

usage: python hobo_minimum.py [R_LIST] [N_LIST] [LAMBDA_LIST]     defaults: the 540 conditions of the manuscript
       python hobo_minimum.py --test                             comparison with all integer points for small cases
output: results/hobo_minimum.csv (conditions already in the file are skipped)
"""
import csv, itertools, math, os, sys
from fractions import Fraction as Fr

import problem
from problem import PAR, RESULTS

D, U, OPT = (Fr(str(v)) for v in (problem.D, problem.U, problem.OPT))     # exact
MAX_NODES = 10_000_000


class Eq9:
    """Eq. 9 for one (R, n, lam), in grid units: E = u^2 * G + sum_{r in A} f_r,
    G = sum_r c_r k_r^2 + lam * (Dk - sum_{r in A} alpha_r k_r + k_s)^2,  Dk = d / u."""

    def __init__(self, R, n, lam):
        self.R, self.n, self.lam = R, n, Fr(lam)
        self.c = [Fr(str(p[0])) for p in PAR[:R]]
        self.f = [Fr(str(p[1])) for p in PAR[:R]]
        self.a = [Fr(str(p[2])) for p in PAR[:R]]
        self.N = 2 ** n - 1
        self.u = U / self.N
        self.Dk = D / self.u

    # ---- exact energy of an integer point (k_r = 0 for r not in A) ----
    def energy(self, A, k, ks):
        G = sum(self.c[r] * k[r] ** 2 for r in range(self.R))
        G += self.lam * (self.Dk - sum(self.a[r] * k[r] for r in A) + ks) ** 2
        return self.u ** 2 * G + sum(self.f[r] for r in A)

    def best_ks(self, T):
        """Slack k_s in [0, N] minimising (Dk - T + k_s)^2 for a fixed T = sum alpha_r k_r (ties: both)."""
        t = T - self.Dk
        cands = {min(max(math.floor(t), 0), self.N), min(max(math.ceil(t), 0), self.N)}
        best = min((self.Dk - T + v) ** 2 for v in cands)
        return [v for v in sorted(cands) if (self.Dk - T + v) ** 2 == best]

    # ---- lower bound of G with some k fixed (cost C0, sum T0) and the reactors in B still free ----
    def bound(self, C0, T0, B):
        Dp = self.Dk - T0
        if Dp <= 0:
            return C0
        S = sum(self.a[r] ** 2 / self.c[r] for r in B)
        return C0 + self.lam * Dp ** 2 / (1 + self.lam * S)

    def kstar(self, T0, B, r):
        """Continuous minimiser of k_r when the reactors in B (r in B) are free: lam alpha_r R' / c_r."""
        Dp = self.Dk - T0
        if Dp <= 0:
            return Fr(0)
        S = sum(self.a[j] ** 2 / self.c[j] for j in B)
        return self.lam * self.a[r] * (Dp / (1 + self.lam * S)) / self.c[r]

    def lb_set(self, A):
        S = sum(self.a[r] ** 2 / self.c[r] for r in A)
        return sum(self.f[r] for r in A) + self.lam * D ** 2 / (1 + self.lam * S)

    # ---- branch and bound inside one reactor set A ----
    def search_set(self, A, Ebest, found):
        """Integer minimum over reactor set A. Ebest: best energy so far (exact); found: list of minimisers.
        Returns (Ebest, nodes)."""
        FA = sum(self.f[r] for r in A)
        u2 = self.u ** 2
        nodes = 0
        k = [0] * self.R

        def rec(i, C0, T0):
            nonlocal Ebest, nodes
            nodes += 1
            if nodes > MAX_NODES:
                raise RuntimeError("too many nodes")
            if i == len(A):                                   # all k_r of A fixed: choose the slack
                for ks in self.best_ks(T0):
                    E = u2 * (C0 + self.lam * (self.Dk - T0 + ks) ** 2) + FA
                    if E < Ebest:
                        Ebest = E
                        found.clear()
                    if E == Ebest and len(found) < 10:
                        found.append((tuple(A), tuple(k), ks))
                return
            r, B = A[i], A[i + 1:]
            Gcap = (Ebest - FA) / u2                         # bound on G that can still beat / tie Ebest

            def phi(v):
                return self.bound(C0 + self.c[r] * v * v, T0 + self.a[r] * v, B)

            k0 = min(max(math.floor(self.kstar(T0, A[i:], r)), 0), self.N)
            v = k0                                           # phi is convex in k_r with minimum at kstar: scan up, then down
            while v <= self.N and (v <= k0 + 1 or phi(v) <= Gcap):
                if phi(v) <= Gcap:
                    k[r] = v
                    rec(i + 1, C0 + self.c[r] * v * v, T0 + self.a[r] * v)
                    Gcap = (Ebest - FA) / u2
                v += 1
            v = k0 - 1
            while v >= 0 and phi(v) <= Gcap:
                k[r] = v
                rec(i + 1, C0 + self.c[r] * v * v, T0 + self.a[r] * v)
                Gcap = (Ebest - FA) / u2
                v -= 1
            k[r] = 0

        rec(0, Fr(0), Fr(0))
        return Ebest, nodes

    def solve(self):
        sets = sorted((self.lb_set(A), A) for m in range(self.R + 1) for A in itertools.combinations(range(self.R), m))
        # starting point: round the continuous optimum of the set with the lowest bound
        A0 = sets[0][1]
        k = [0] * self.R
        for r in A0:
            k[r] = min(max(round(self.kstar(0, A0, r)), 0), self.N)
        T = sum(self.a[r] * k[r] for r in A0)
        Ebest = self.energy(A0, k, self.best_ks(T)[0])
        found, nodes, searched = [], 0, 0
        for lb, A in sets:
            if lb > Ebest:
                break
            Ebest, nd = self.search_set(list(A), Ebest, found)
            nodes += nd
            searched += 1
        return Ebest, found, dict(sets_searched=searched, nodes=nodes,
                                  next_lb_gap=(float(sets[searched][0] - Ebest) if searched < len(sets) else float("inf")))

    # ---- helpers for the output ----
    def describe(self, A, k, ks):
        x = [self.u * k[r] for r in range(self.R)]
        y = [1 if r in A else 0 for r in range(self.R)]
        obj = sum(self.c[r] * x[r] ** 2 + self.f[r] * y[r] for r in range(self.R))
        prod = sum(self.a[r] * y[r] * x[r] for r in range(self.R))
        bits = "".join(map(str, y))
        for r in range(self.R):
            bits += "".join(str((k[r] >> j) & 1) for j in range(self.n))     # least significant bit first (as hobo_builder)
        bits += "".join(str((ks >> j) & 1) for j in range(self.n))
        return dict(y="".join(map(str, y)), x=[float(v) for v in x], obj=obj, prod=prod, bits=bits)


def brute(P):
    """All integer points (small n only), exact: for testing the branch and bound."""
    best = None
    for m in range(P.R + 1):
        for A in itertools.combinations(range(P.R), m):
            for kA in itertools.product(range(P.N + 1), repeat=m):
                k = [0] * P.R
                for r, v in zip(A, kA):
                    k[r] = v
                for ks in range(P.N + 1):
                    E = P.energy(A, k, ks)
                    if best is None or E < best:
                        best = E
    return best


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--test" in sys.argv:                              # branch and bound vs all points, small cases
        for R, n, lam in [(2, 4, 100), (2, 4, 100000), (2, 5, 1000), (3, 4, 1000), (3, 4, 10)]:
            P = Eq9(R, n, lam)
            E, found, info = P.solve()
            Eb = brute(P)
            print(f"test R={R} n={n} lam={lam}: branch and bound {float(E):.12f}  all points {float(Eb):.12f}  equal={E == Eb}")
        return
    R_list = [int(v) for v in args[0].split(",")] if len(args) > 0 else list(range(2, 7))
    n_list = [int(v) for v in args[1].split(",")] if len(args) > 1 else list(range(4, 31))
    lam_list = [int(float(v)) for v in args[2].split(",")] if len(args) > 2 else [100, 1000, 10000, 100000]
    out = os.path.join(RESULTS, "hobo_minimum.csv")
    done = set()
    if os.path.exists(out):
        with open(out) as fh:
            done = {(int(r["R"]), int(r["n"]), int(r["lambda"])) for r in csv.DictReader(fh)}
    for R, lam, n in itertools.product(R_list, lam_list, n_list):
        if (R, n, lam) in done:
            continue
        P = Eq9(R, n, lam)
        E, found, info = P.solve()
        d = P.describe(*found[0])
        row = {"R": R, "n": n, "lambda": lam, "E_min": repr(float(E)), "E_min_exact": str(E), "minimizers": len(found), "y": d["y"],
               "x": " ".join(repr(v) for v in d["x"]), "s": repr(float(P.u * found[0][2])), "obj": repr(float(d["obj"])), "prod": repr(float(d["prod"])),
               "demand_met": d["prod"] >= D, "cost_above_optimum_pct": repr(float((d["obj"] / OPT - 1) * 100)), "bits": d["bits"], **info}
        new = not os.path.exists(out)
        with open(out, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"R={R} n={n} lambda={lam}: E_min={float(E):.12f}  y={d['y']}  demand_met={d['prod'] >= D}", flush=True)


if __name__ == "__main__":
    main()
