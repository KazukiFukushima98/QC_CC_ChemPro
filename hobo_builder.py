"""HOBO of the reactor selection problem (Eq. 9) and its conversion to a QUBO.

    E = sum_i (c_i x_i^2 + f_i y_i) + lambda (sum_i alpha_i x_i y_i - d - s)^2

x_i and s are encoded with n bits each on [0, 5] (Eq. 8). The polynomial is a dictionary {tuple of variable indices: coefficient}.
Order of the variables: y_1 ... y_R, bits of x_1, ..., bits of x_R, bits of s (least significant bit first).
"""
import numpy as np

from problem import D, U, case


class ReactorHOBO:
    def __init__(self, R, n, lam):
        self.R, self.n, self.lam = R, n, float(lam)
        self.c, self.f, self.alpha = case(R)
        self.nvar = R + (R + 1) * n
        self.w = U / (2 ** n - 1) * 2.0 ** np.arange(n)          # weights of the bits (Eq. 8)
        self.names = [f"y{i + 1}" for i in range(R)] + [f"{v}_{k}" for v in [f"x{i + 1}" for i in range(R)] + ["s"] for k in range(n)]
        self.poly = self._build()

    def xbits(self, i): return range(self.R + i * self.n, self.R + (i + 1) * self.n)
    def sbits(self): return range(self.R + self.R * self.n, self.nvar)

    @staticmethod
    def _mul(a, b):                                              # product of two polynomials with q^2 = q
        out = {}
        for ka, va in a.items():
            for kb, vb in b.items():
                k = tuple(sorted(set(ka) | set(kb)))
                out[k] = out.get(k, 0.0) + va * vb
        return out

    @staticmethod
    def _add(out, a, scale=1.0):
        for k, v in a.items():
            out[k] = out.get(k, 0.0) + scale * v

    def _lin(self, bits, extra=()):                              # sum_k w_k q_k, times the variables in extra
        return {tuple(sorted(set(extra) | {b})): float(wk) for b, wk in zip(bits, self.w)}

    def _build(self):
        E = {}
        for i in range(self.R):
            x = self._lin(self.xbits(i))
            self._add(E, self._mul(x, x), self.c[i])             # c_i x_i^2
            self._add(E, {(i,): self.f[i]})                      # f_i y_i
        g = {(): D}                                              # d - sum_i alpha_i x_i y_i + s
        for i in range(self.R):
            self._add(g, self._lin(self.xbits(i), extra=(i,)), -self.alpha[i])
        self._add(g, self._lin(self.sbits()))
        self._add(E, self._mul(g, g), self.lam)
        return {k: v for k, v in E.items() if abs(v) > 0.0}

    def decode(self, bits):
        """y, x, cost (Eq. 7), total output, and value of Eq. 9 of a bit string, in double precision"""
        b = np.asarray(bits, float)
        y = b[:self.R]
        x = np.array([b[list(self.xbits(i))] @ self.w for i in range(self.R)])
        s = b[list(self.sbits())] @ self.w
        obj = float(np.sum(self.c * x ** 2) + np.sum(self.f * y))
        prod = float(np.sum(self.alpha * y * x))
        return dict(y=tuple(int(v) for v in y), x=x, obj=obj, prod=prod, energy=obj + self.lam * float((D - prod + s) ** 2))

    def to_amplify(self, gen):
        """the same polynomial as an Amplify Poly; returns it with its variables"""
        from amplify import Poly
        q = gen.array("Binary", self.nvar)
        p = Poly(0.0)
        for k, v in self.poly.items():
            t = Poly(v)
            for i in k:
                t = t * q[i]
            p = p + t
        return p, q


def to_qubo(hobo, method="IshikawaKZFD"):
    """QUBO obtained from the HOBO with Amplify (method: IshikawaKZFD or Substitute); returns {indices: coefficient} and the number
    of variables. The first hobo.nvar variables are those of the HOBO."""
    from amplify import AcceptableDegrees, Model, VariableGenerator
    poly, _ = hobo.to_amplify(VariableGenerator())
    im, _ = Model(poly).to_intermediate_model(AcceptableDegrees(objective={"Binary": "Quadratic"}), quadratization_method=method)
    # Substitute gives constraints "product = auxiliary variable"; they are added as penalties with the weights set by Amplify
    q = im.to_unconstrained_poly() if len(im.constraints) else im.objective
    return {tuple(sorted(k)): v for k, v in q.as_dict().items() if v != 0}, len(im.variables)


def to_hobotan(poly, names, device="cuda:0", dtype="float32"):
    """input of the hobotan samplers (without the constant term) and the constant term"""
    import torch
    terms = [(k, v) for k, v in poly.items() if len(k) > 0]
    order = max(len(k) for k, _ in terms)
    idx = np.array([[k[0]] * (order - len(k)) + list(k) for k, _ in terms]).T
    indices = torch.tensor(idx, dtype=torch.int, device=device)
    values = torch.tensor(np.array([v for _, v in terms]), dtype=getattr(torch, dtype), device=device)
    return [indices, values, {nm: i for i, nm in enumerate(names)}, len(names), [], []], poly.get((), 0.0)
