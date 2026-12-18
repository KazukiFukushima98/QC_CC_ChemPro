"""Reactor selection problem of the manuscript (Eq. 7): parameters and success criterion."""
import os

# (c_i, f_i, alpha_i) of candidate reactors 1-6; a problem with R candidates uses the first R of them
PAR = [(1.5, 6.1, 0.75), (1.0, 5.9, 0.80), (1.2, 6.0, 0.70), (1.1, 7.2, 0.80), (0.9, 7.5, 0.75), (0.8, 7.6, 0.70)]
D = 3.0           # demand d
U = 5.0           # upper bound of x_i and upper end of the encoding of the slack variable s
OPT = 19.9625     # optimal value of Eq. 7 for all R (gurobi_minlp.py)

RESULTS = os.environ.get("QCCC_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
os.makedirs(RESULTS, exist_ok=True)


def case(R):
    """c, f, alpha (tuples) of the problem with R candidate reactors"""
    return tuple(p[0] for p in PAR[:R]), tuple(p[1] for p in PAR[:R]), tuple(p[2] for p in PAR[:R])


def met(prod):
    """demand met (Section 3.3)"""
    return bool(prod >= D - 1e-9)


def success(obj, prod, eps=0.01):
    """main criterion (Section 3.3): demand met and cost at most (1 + eps) times the optimal value"""
    return met(prod) and bool(obj <= OPT * (1 + eps))
