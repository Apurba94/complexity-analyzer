"""Symbolic complexity values n^p * log^q n (or exponential) used by the static analysers."""


class Cx:
    __slots__ = ("p", "q", "exp")

    def __init__(self, p=0.0, q=0, exp=False):
        self.p, self.q, self.exp = float(p), int(q), bool(exp)

    def __mul__(self, other):
        return Cx(self.p + other.p, self.q + other.q, self.exp or other.exp)

    def key(self):
        return (self.exp, round(self.p, 6), self.q)

    def __eq__(self, other):
        return isinstance(other, Cx) and self.key() == other.key()

    def __hash__(self):
        return hash(self.key())

    def __lt__(self, other):
        return self.key() < other.key()

    def __repr__(self):
        return "Cx(%s)" % self

    def __str__(self):
        if self.exp:
            return "O(2^n)"
        parts = []
        whole = int(self.p + 1e-9)
        frac = self.p - whole
        if abs(frac) < 1e-9:
            if whole == 1:
                parts.append("n")
            elif whole > 1:
                parts.append("n^%d" % whole)
        elif abs(frac - 0.5) < 1e-9:
            if whole == 1:
                parts.append("n")
            elif whole > 1:
                parts.append("n^%d" % whole)
            parts.append("sqrt n")
        else:
            parts.append("n^%g" % round(self.p, 2))
        if self.q == 1:
            parts.append("log n")
        elif self.q > 1:
            parts.append("log^%d n" % self.q)
        return "O(%s)" % " ".join(parts or ["1"])


CONST = Cx()
LOG = Cx(0, 1)
SQRT = Cx(0.5)
N = Cx(1)
NLOGN = Cx(1, 1)
EXP = Cx(exp=True)


def cmax(*items):
    best = CONST
    for c in items:
        if c.key() > best.key():
            best = c
    return best


def master(a, body):
    """T(n) = a T(n/2) + body(n)  (master theorem with b = 2, body = n^d log^q n)."""
    import math
    if a <= 0:
        return body
    crit = math.log2(a)
    d = body.p
    if abs(d - crit) < 1e-9:
        return body * LOG
    if d < crit:
        return Cx(round(crit, 3)) if crit > 0 else body * LOG
    return body
