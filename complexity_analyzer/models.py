"""Complexity models and curve fitting.

Each model is t(n) = a + c * f(n) with a >= 0 (fixed overhead such as process start-up) and c > 0.
Fitting minimises *relative* error, so small and large inputs count equally; the simplest model whose
error is within a tolerance of the best one wins (Occam's razor against over-fitting noise)."""
import math
import re


def _log(n):
    return max(math.log2(n), 1.0) if n > 0 else 1.0


def _exp2(n):
    return math.ldexp(1.0, int(n)) if n < 1000 else float("inf")


def _factorial(n):
    return float(math.factorial(int(n))) if n < 170 else float("inf")


MODELS = [
    ("O(1)", lambda n: 1.0),
    ("O(log n)", _log),
    ("O(sqrt n)", lambda n: math.sqrt(n)),
    ("O(n)", lambda n: float(n)),
    ("O(n log n)", lambda n: n * _log(n)),
    ("O(n log^2 n)", lambda n: n * _log(n) ** 2),
    ("O(n sqrt n)", lambda n: float(n) ** 1.5),
    ("O(n^2)", lambda n: float(n) ** 2),
    ("O(n^2 log n)", lambda n: float(n) ** 2 * _log(n)),
    ("O(n^3)", lambda n: float(n) ** 3),
    ("O(2^n)", _exp2),
]
NAMES = [m[0] for m in MODELS]
FUNCS = dict(MODELS)


class Fit:
    def __init__(self, model, a, c, error):
        self.model, self.a, self.c, self.error = model, a, c, error

    def predict(self, n):
        return self.a + self.c * complexity_function(self.model)(n)

    def as_dict(self):
        return {"model": self.model, "overhead": self.a, "coefficient": self.c, "error": self.error}

    def __repr__(self):
        return "Fit(%s, a=%.3g, c=%.3g, err=%.3f)" % (self.model, self.a, self.c, self.error)


def fit_model(model, points, intercept=True):
    f = complexity_function(model)
    xs = [f(n) for n, _ in points]
    ts = [max(t, 1e-9) for _, t in points]
    if not points or any(math.isinf(x) or x <= 0 for x in xs):
        return Fit(model, 0.0, 0.0, float("inf"))
    w = [1.0 / (t * t) for t in ts]
    constant = len(set(xs)) == 1
    a = 0.0
    if intercept and not constant:
        sw = sum(w)
        sx = sum(wi * x for wi, x in zip(w, xs))
        sxx = sum(wi * x * x for wi, x in zip(w, xs))
        st = sum(wi * t for wi, t in zip(w, ts))
        sxt = sum(wi * x * t for wi, x, t in zip(w, xs, ts))
        det = sw * sxx - sx * sx
        if det > 1e-12 * sw * sxx:
            c = (sw * sxt - sx * st) / det
            a = (st - c * sx) / sw
        else:
            c = sxt / sxx
        if a < 0 or c <= 0:
            a = 0.0
            c = sxt / sxx
    else:
        c = sum(wi * x * t for wi, x, t in zip(w, xs, ts)) / sum(wi * x * x for wi, x in zip(w, xs))
    if c <= 0:
        return Fit(model, a, c, float("inf"))
    err = math.sqrt(sum(((t - a - c * x) / t) ** 2 for x, t in zip(xs, ts)) / len(ts))
    return Fit(model, a, c, err)


def rank(points, intercept=True, models=None):
    fits = [fit_model(m, points, intercept) for m in (models or NAMES)]
    return sorted(fits, key=lambda f: f.error)


def best_fit(points, intercept=True, tolerance=0.1, slack=0.005, models=None):
    """Simplest model whose error <= best * (1 + tolerance) + slack. Returns (fit, ranking)."""
    order = models or NAMES
    fits = {m: fit_model(m, points, intercept) for m in order}
    best = min(f.error for f in fits.values())
    for m in order:
        if fits[m].error <= best * (1 + tolerance) + slack:
            return fits[m], sorted(fits.values(), key=lambda f: f.error)
    raise ValueError("no model fits")


def loglog_slope(points, tail=0.5):
    """Exponent estimate from the largest inputs (where overhead matters least)."""
    pts = sorted((n, t) for n, t in points if n > 0 and t > 0)
    k = max(2, int(math.ceil(len(pts) * tail)))
    pts = pts[-k:]
    if len(pts) < 2:
        return None
    xs = [math.log(n) for n, _ in pts]
    ys = [math.log(t) for _, t in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else None


def doubling_ratios(points):
    """t(next)/t(prev) for consecutive sizes, with the size ratio: [(n, ratio_n, ratio_t)]."""
    pts = sorted(points)
    return [(n2, n2 / n1, (t2 / t1) if t1 > 0 else float("inf")) for (n1, t1), (n2, t2) in zip(pts, pts[1:])]


_TERM = re.compile(r"(\d+(?:\.\d+)?)\^n|n!|n\^(\d+(?:\.\d+)?)|n|log\^(\d+)\s*n|log\s*n|sqrt\s*n|\d+(?:\.\d+)?|\*|·")


def complexity_function(text):
    """Callable for an O(...) string: 'O(n log^2 n)', 'n^2', 'n sqrt n', '2^n', 'n!', '1'."""
    if text in FUNCS:
        return FUNCS[text]
    s = text.strip()
    m = re.fullmatch(r"O\s*\((.*)\)", s)
    if m:
        s = m.group(1)
    s = s.replace("lg", "log").replace("√n", "sqrt n").strip()
    pos, factors = 0, []
    while pos < len(s):
        if s[pos].isspace():
            pos += 1
            continue
        t = _TERM.match(s, pos)
        if not t:
            raise ValueError("cannot parse complexity %r" % text)
        tok = t.group(0)
        if t.group(1):
            base = float(t.group(1))
            factors.append(lambda n, b=base: b ** n if n * math.log2(b) < 1000 else float("inf"))
        elif tok == "n!":
            factors.append(_factorial)
        elif t.group(2):
            e = float(t.group(2))
            factors.append(lambda n, e=e: float(n) ** e)
        elif tok == "n":
            factors.append(float)
        elif t.group(3):
            e = int(t.group(3))
            factors.append(lambda n, e=e: _log(n) ** e)
        elif tok.startswith("log"):
            factors.append(_log)
        elif tok.startswith("sqrt"):
            factors.append(math.sqrt)
        elif tok in ("*", "·"):
            pass
        else:
            k = float(tok)
            factors.append(lambda n, k=k: k)
        pos = t.end()

    def f(n):
        v = 1.0
        for g in factors:
            v *= g(n)
        return v
    return f
