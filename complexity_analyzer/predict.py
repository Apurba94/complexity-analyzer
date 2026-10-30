"""Time-limit predictions: rules of thumb, extrapolation of measured fits, and constraint parsing."""
import math
import re

from .models import NAMES, complexity_function

# simple operations per second, deliberately conservative
OPS_PER_SEC = {"cpp": 3e8, "c": 3e8, "rust": 3e8, "go": 2e8, "java": 1.5e8, "kotlin": 1.5e8, "cs": 1.5e8,
               "js": 1e8, "pypy": 5e7, "py": 1e7}


def rate(lang):
    try:
        return OPS_PER_SEC[lang]
    except KeyError:
        raise ValueError("unknown language %r (known: %s)" % (lang, ", ".join(sorted(OPS_PER_SEC))))


def estimate_seconds(model, n, lang="cpp", constant=1.0):
    return constant * complexity_function(model)(n) / rate(lang)


def verdict(seconds, time_limit):
    if seconds <= 0.5 * time_limit:
        return "OK"
    if seconds <= time_limit:
        return "RISKY"
    return "TLE"


def max_n(model, time_limit=1.0, lang="cpp", constant=1.0, hi=10 ** 18):
    """Largest n with estimated time <= time_limit (binary search; f must be non-decreasing)."""
    f = complexity_function(model)
    budget = time_limit * rate(lang) / constant
    if f(1) > budget:
        return 0
    lo, top = 1, hi
    while lo < top:
        mid = (lo + top + 1) // 2
        try:
            ok = f(mid) <= budget
        except OverflowError:
            ok = False
        if ok:
            lo = mid
        else:
            top = mid - 1
    return lo


def feasibility_table(time_limit=1.0, lang="cpp", models=None):
    return [(m, max_n(m, time_limit, lang)) for m in (models or NAMES)]


def feasible_models(n, time_limit=1.0, lang="cpp", models=None):
    """Complexities that fit in the time limit for input size n, slowest acceptable last."""
    return [m for m in (models or NAMES) if estimate_seconds(m, n, lang) <= time_limit]


def predict_from_fit(fit, n, time_limit=None):
    t = fit.predict(n)
    return (t, verdict(t, time_limit)) if time_limit else (t, None)


# ---- constraints parsing ----
_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_LE = r"(?:≤|<=|=<|\\leq?\b|\\le\b|&lt;=|&le;|⩽)"
NUM_RE = re.compile(r"""(?:(\d+(?:\.\d+)?)\s*(?:\*|·|⋅|×|\\cdot|\\times|x)\s*)?
    (?:10\s*\^\s*\{?\s*(\d+)\s*\}?|10([⁰¹²³⁴⁵⁶⁷⁸⁹]+)|(\d+(?:\.\d+)?)[eE](\d+)|(\d{1,3}(?:[ , ]\d{3})+(?!\d)|\d+))""", re.X)
_CONSTRAINT = re.compile(r"(?:^|[\s(,;$|])((?:[A-Za-z][A-Za-z_0-9]*\|?\s*,\s*)*[A-Za-z][A-Za-z_0-9]*)\|?\s*\$?\s*"
                         + _LE + r"\s*\$?\s*")


def parse_number(text):
    m = NUM_RE.match(text.strip())
    if not m:
        raise ValueError("not a number: %r" % text)
    return _num_value(m)


def _num_value(m):
    mult = float(m.group(1)) if m.group(1) else 1.0
    if m.group(2):
        v = mult * 10 ** int(m.group(2))
    elif m.group(3):
        v = mult * 10 ** int(m.group(3).translate(_SUP))
    elif m.group(4):
        v = mult * float(m.group(4)) * 10 ** int(m.group(5))
    else:
        v = mult * int(re.sub(r"[ , ]", "", m.group(6)))
    return int(v) if float(v).is_integer() else v


def parse_constraints(text):
    """'1 ≤ n, m ≤ 2·10^5; 1 ≤ a_i ≤ 10^9' -> {'n': 200000, 'm': 200000, 'a_i': 1000000000}"""
    out = {}
    for m in _CONSTRAINT.finditer(text):
        num = NUM_RE.match(text, m.end())
        if not num:
            continue
        value = _num_value(num)
        for var in re.split(r"\s*,\s*", m.group(1)):
            var = var.strip("| ")
            if var and not var[0].isdigit():
                out[var] = max(out.get(var, value), value)
    return out


def main_size(constraints):
    for key in ("n", "N", "m", "M", "q", "Q", "k", "K"):
        if key in constraints:
            return key, constraints[key]
    small = {k: v for k, v in constraints.items() if v < 10 ** 7}
    if small:
        k = max(small, key=small.get)
        return k, small[k]
    return None, None


def advise(constraints_text, time_limit=1.0, lang="cpp"):
    """Human-readable advice: which complexities are acceptable for the parsed constraints."""
    cons = parse_constraints(constraints_text)
    var, n = main_size(cons)
    if n is None:
        return cons, None, []
    return cons, (var, n), feasible_models(n, time_limit, lang)


def ops_string(x):
    if math.isinf(x):
        return "inf"
    if x < 1e4:
        return "%.0f" % x
    e = int(math.floor(math.log10(x)))
    return "%.1fe%d" % (x / 10 ** e, e)
