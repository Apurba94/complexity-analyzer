"""Static complexity estimation and performance lint for C++ solutions.

A brace-aware scanner (no full parser): it tracks the stack of loops at every point of each function,
classifies each loop header (linear, constant, logarithmic, square root, harmonic), inlines calls to
other functions of the file, and classifies recursion like the Python analyser."""
import re

from .cx import CONST, EXP, LOG, N, NLOGN, SQRT, Cx, cmax, master

KEYWORDS = {"if", "for", "while", "switch", "catch", "return", "sizeof", "do", "else", "case", "new", "delete"}
_FUNC = re.compile(r"\b([A-Za-z_]\w*)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)\s*(?:const\s*)?(?:noexcept\s*)?"
                   r"(?:->\s*[\w:<>]+\s*)?\{")
_LAMBDA = re.compile(r"\b(?:auto|function\s*<[^>]*>)\s+([A-Za-z_]\w*)\s*=\s*\[[^\]]*\]\s*\(([^()]*)\)\s*"
                     r"(?:mutable\s*)?(?:->\s*[\w:<>]+\s*)?\{")
_LOOP = re.compile(r"\b(for|while)\s*\(")
_DO = re.compile(r"\bdo\s*\{")
_CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
SORTS = {"sort", "stable_sort", "partial_sort", "nth_element"}
LOGS = {"lower_bound", "upper_bound", "binary_search", "equal_range", "__lg", "__builtin_clz"}
LINEAR = {"memset", "fill", "accumulate", "reverse", "iota", "count", "find", "max_element", "min_element",
          "unique", "copy"}


def clean(code):
    """Remove comments, string and char literals (replaced by placeholders) and preprocessor lines."""
    out, i, n = [], 0, len(code)
    while i < n:
        c = code[i]
        if code.startswith("//", i):
            j = code.find("\n", i)
            i = n if j < 0 else j
        elif code.startswith("/*", i):
            j = code.find("*/", i + 2)
            i = n if j < 0 else j + 2
        elif c == '"' or (c == "'" and not (i > 0 and code[i - 1].isdigit())):
            j = i + 1
            while j < n and code[j] != c:
                j += 2 if code[j] == "\\" else 1
            out.append('""' if c == '"' else "' '")
            i = j + 1
        else:
            out.append(c)
            i += 1
    text = "".join(out)
    return "\n".join("" if l.lstrip().startswith("#") else l for l in text.split("\n"))


def match_close(code, i, open_ch="(", close_ch=")"):
    depth = 0
    for j in range(i, len(code)):
        if code[j] == open_ch:
            depth += 1
        elif code[j] == close_ch:
            depth -= 1
            if depth == 0:
                return j
    return len(code) - 1


class CppFunction:
    def __init__(self, name, params, body, start, lambda_=False):
        self.name, self.params, self.body, self.start, self.is_lambda = name, params, body, start, lambda_
        self.cost = CONST
        self.loop_depth = 0
        self.recursion = None
        self.self_calls = 0
        self.notes = []

    def as_dict(self):
        return {"name": self.name, "estimate": str(self.cost), "loop_depth": self.loop_depth,
                "recursion": self.recursion, "notes": self.notes}


def find_functions(code):
    funcs = []
    for rx, lam in ((_FUNC, False), (_LAMBDA, True)):
        for m in rx.finditer(code):
            name = m.group(1)
            if name in KEYWORDS:
                continue
            open_brace = m.end() - 1
            close = match_close(code, open_brace, "{", "}")
            funcs.append(CppFunction(name, m.group(2), code[open_brace + 1:close], m.start(), lam))
    # drop matches that are really control statements inside bodies (e.g. a call followed by a block)
    return sorted(funcs, key=lambda f: f.start)


def classify_for(header, loopvars):
    inner = header[header.index("(") + 1:-1]
    if ":" in inner and ";" not in inner:
        return N, None                                   # range-based for
    parts = inner.split(";")
    if len(parts) != 3:
        return N, None
    init, cond, step = parts
    var = None
    m = re.search(r"([A-Za-z_]\w*)\s*=", init)
    if m:
        var = m.group(1)
    if re.search(r"(\*=|/=)\s*\d+|<<=\s*\d+|>>=\s*\d+|=\s*\w+\s*[*/]\s*2\b", step):
        return LOG, var
    if re.search(r"\b(\w+)\s*\*\s*\1\b\s*<=?", cond):
        return SQRT, var
    m = re.search(r"\+=\s*([A-Za-z_]\w*)\s*$", step.strip())
    if m and m.group(1) in loopvars:
        return LOG, var                                  # harmonic
    m = re.search(r"<=?\s*(\d+)\s*$", cond.strip())
    if m and int(m.group(1)) <= 64:
        return CONST, var                                # bits / alphabet / directions
    return N, var


def classify_while(cond, body):
    if re.search(r"\b(\w+)\s*\*\s*\1\b\s*<=?", cond):
        return SQRT
    names = set(re.findall(r"[A-Za-z_]\w*", cond))
    for v in names:
        if re.search(r"\b%s\s*(/=|>>=|\*=|<<=)\s*\d+" % re.escape(v), body) or \
                re.search(r"\b%s\s*=\s*%s\s*[/>]" % (re.escape(v), re.escape(v)), body):
            return LOG
    if len(names) >= 2 and re.search(r"(/\s*2\b|>>\s*1\b)", body):
        return LOG                                       # binary search on [lo, hi]
    return N


class CppAnalyzer:
    def __init__(self, source):
        self.source = source
        self.code = clean(source)
        self.functions = find_functions(self.code)
        self.by_name = {}
        for f in self.functions:
            self.by_name.setdefault(f.name, f)
        self._done, self._busy = {}, set()

    def cost_of(self, name):
        if name in self._done:
            return self._done[name]
        if name in self._busy:
            return CONST
        self._busy.add(name)
        f = self.by_name[name]
        self.analyze(f)
        self._busy.discard(name)
        self._done[name] = f.cost
        return f.cost

    def scan(self, f):
        """Return (cost of the body excluding recursion, max loop depth, self-call contexts)."""
        code = f.body
        stack = []                     # entries: [kind, factor, var]; kind in brace/loop/stmt
        pending = None
        best, depth_max, calls = CONST, 0, []
        i, n = 0, len(code)

        def product():
            c = CONST
            for _, fac, _ in stack:
                c = c * fac
            return c

        def loop_depth():
            return sum(1 for k, fac, _ in stack if k in ("loop", "stmt") and fac != CONST)

        while i < n:
            m = _LOOP.match(code, i) if code[i] in "fw" and (i == 0 or not (code[i - 1].isalnum() or code[i - 1] == "_")) else None
            if m:
                close = match_close(code, m.end() - 1)
                header = code[i:close + 1]
                loopvars = [v for _, _, v in stack if v]
                k = close + 1
                while k < n and code[k].isspace():
                    k += 1
                if m.group(1) == "for":
                    factor, var = classify_for(header, loopvars)
                else:
                    end = match_close(code, k, "{", "}") if k < n and code[k] == "{" else code.find(";", k)
                    factor, var = classify_while(header, code[k:end]), None
                if k < n and code[k] == "{":
                    pending = (factor, var)
                    i = k
                else:
                    stack.append(["stmt", factor, var])
                    i = close + 1
                best = cmax(best, product() * (pending[0] if pending else CONST))
                depth_max = max(depth_max, loop_depth() + (1 if pending and pending[0] != CONST else 0))
                continue
            dm = _DO.match(code, i) if code[i] == "d" else None
            if dm:
                pending = (N, None)
                i = dm.end() - 1
                continue
            c = code[i]
            if c == "{":
                if pending:
                    stack.append(["loop", pending[0], pending[1]])
                    pending = None
                else:
                    stack.append(["brace", CONST, None])
                best = cmax(best, product())
                depth_max = max(depth_max, loop_depth())
                i += 1
                continue
            if c == "}":
                while stack and stack[-1][0] == "stmt":
                    stack.pop()
                if stack:
                    stack.pop()
                rest = code[i + 1:i + 12].lstrip()
                if not rest.startswith("else") and not rest.startswith("while"):
                    while stack and stack[-1][0] == "stmt":
                        stack.pop()
                i += 1
                continue
            if c == ";":
                while stack and stack[-1][0] == "stmt":
                    stack.pop()
                i += 1
                continue
            cm = _CALL.match(code, i) if (c.isalpha() or c == "_") and (i == 0 or not (code[i - 1].isalnum() or code[i - 1] == "_")) else None
            if cm:
                name = cm.group(1)
                if name == f.name or (f.is_lambda and name == "self"):
                    close = match_close(code, cm.end() - 1)
                    calls.append((code[cm.end():close], code[max(0, i - 8):i]))
                elif name in SORTS:
                    best = cmax(best, product() * NLOGN)
                elif name in LOGS:
                    best = cmax(best, product() * LOG)
                elif name in LINEAR:
                    best = cmax(best, product() * N)
                elif name in self.by_name and name not in KEYWORDS and self.by_name[name] is not f:
                    best = cmax(best, product() * self.cost_of(name))
                i = cm.end() - 1
                continue
            i += 1
        return best, depth_max, calls

    def analyze(self, f):
        body, depth, calls = self.scan(f)
        f.loop_depth = depth
        if not calls:
            f.cost = body
            return
        returns = all("return" in before for _, before in calls)
        a = 1 if returns and len(calls) >= 2 else len(calls)
        f.self_calls = a
        divide = any(re.search(r"\bmid\b|\bm\s*[+-]|/\s*2\b|>>\s*1\b|\bmd\b", args) for args, _ in calls)
        memo = re.search(r"\b(dp|memo)\s*\[", f.body) and re.search(r"(!=|==)\s*-\s*1|\bvis|\bcalc", f.body)
        in_loop_over_adj = re.search(r"for\s*\(\s*(auto|int|const auto)\s*&?\s*\w+\s*:\s*\w+\s*\[", f.body)
        if memo:
            f.recursion = "memoized"
            params = [p for p in f.params.split(",") if p.strip() and "auto self" not in p and "&" not in p]
            f.cost = Cx(max(1, len(params))) * body
            f.notes.append("memoised recursion: about (number of states) x (work per state)")
        elif in_loop_over_adj:
            f.recursion = "traversal"
            f.cost = cmax(N, body)
            f.notes.append("graph/tree traversal: O(n + m) when each vertex is visited once")
        elif divide:
            f.recursion = "divide"
            f.cost = master(a, body)
        elif a >= 2:
            f.recursion = "branching"
            f.cost = EXP
            f.notes.append("branching recursion without memoisation: exponential")
        else:
            f.recursion = "linear"
            f.cost = N * body

    def lint(self):
        notes = []
        src, code = self.source, self.code

        def line_of(pos, text=code):
            return text.count("\n", 0, pos) + 1
        if re.search(r"\bcin\s*>>", code) and not re.search(r"sync_with_stdio\s*\(\s*(false|0)\s*\)", code):
            notes.append((line_of(re.search(r"\bcin\s*>>", code).start()),
                          "cin without ios::sync_with_stdio(false); cin.tie(nullptr): slow input"))
        for m in re.finditer(r"\bendl\b", code):
            notes.append((line_of(m.start()), "endl flushes the stream: use '\\n' inside loops"))
            break
        for m in re.finditer(r"\bunordered_(map|set)\s*<", code):
            notes.append((line_of(m.start()), "unordered_%s can be hacked with anti-hash tests: use a custom hash"
                          % m.group(1)))
            break
        for m in re.finditer(r"\b(\w+)\s*=\s*\1\s*\+", code):
            notes.append((line_of(m.start()), "s = s + ... copies the string: use += or push_back"))
        for m in re.finditer(r"\.size\(\)\s*-\s*\d", code):
            notes.append((line_of(m.start()), ".size() - k is unsigned and wraps around when the container is small"))
        for m in re.finditer(r"\bpow\s*\(", code):
            notes.append((line_of(m.start()), "pow() works in floating point: use integer multiplication / binpow"))
            break
        for m in re.finditer(r"\bint\s+\w+\s*=\s*\w+\s*\*\s*\w+\s*;", code):
            notes.append((line_of(m.start()), "int product may overflow: use long long"))
        return notes


class CppReport:
    def __init__(self, overall, functions, notes):
        self.overall, self.functions, self.notes = overall, functions, notes

    def as_dict(self):
        return {"estimate": str(self.overall), "functions": [f.as_dict() for f in self.functions],
                "notes": [{"line": l, "message": m} for l, m in self.notes]}


def analyze_cpp(source):
    a = CppAnalyzer(source)
    for f in a.functions:
        a.cost_of(f.name)
    overall = a._done.get("main") or cmax(*a._done.values()) if a._done else CONST
    notes = a.lint()
    for f in a.functions:
        notes += [(0, "%s: %s" % (f.name, msg)) for msg in f.notes]
    seen, funcs = set(), []
    for f in a.functions:
        if f.name not in seen:
            seen.add(f.name)
            funcs.append(a.by_name[f.name])
    return CppReport(overall, funcs, notes)
