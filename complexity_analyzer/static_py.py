"""Static complexity estimation and performance lint for Python solutions (AST based).

Heuristics, not proofs: loops over range(<expression>) cost n, loops over constants cost 1, halving
loops and binary searches cost log n, `j in range(i, n, i)` style harmonic loops cost log n, calls to
user functions are inlined, and recursion is classified as linear, divide-and-conquer (master
theorem), branching (exponential), memoised (states x work) or graph traversal (n + m)."""
import ast

from .cx import CONST, EXP, LOG, N, NLOGN, SQRT, Cx, cmax, master

LINEAR_BUILTINS = {"sum", "max", "min", "list", "set", "tuple", "any", "all", "dict", "frozenset", "Counter",
                   "deque", "bytearray", "bytes", "str.join"}
TESTCASE_NAMES = {"t", "T", "tc", "tt", "tests", "cases", "_t"}
MEMO_DECORATORS = {"lru_cache", "cache", "memoize", "memo"}


class FunctionInfo:
    def __init__(self, name, lineno):
        self.name, self.lineno = name, lineno
        self.cost = CONST
        self.loop_depth = 0
        self.recursion = None          # None | linear | divide | branching | memoized | traversal
        self.self_calls = 0
        self.notes = []

    def as_dict(self):
        return {"name": self.name, "line": self.lineno, "estimate": str(self.cost), "loop_depth": self.loop_depth,
                "recursion": self.recursion, "notes": self.notes}


def _value_kind(v):
    if isinstance(v, (ast.List, ast.ListComp)):
        return "list"
    if isinstance(v, ast.BinOp) and isinstance(v.op, ast.Mult) and isinstance(v.left, ast.List):
        return "list"
    if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "list":
        return "list"
    if isinstance(v, ast.JoinedStr) or (isinstance(v, ast.Constant) and isinstance(v.value, str)):
        return "str"
    return None


def _walk_no_defs(node):
    """ast.walk that does not descend into nested function/class definitions."""
    stack = [node]
    while stack:
        cur = stack.pop()
        yield cur
        for child in ast.iter_child_nodes(cur):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                stack.append(child)


def _loop_depth(stmts):
    best = 0
    for s in stmts:
        for child_list, is_loop in _children_blocks(s):
            best = max(best, (1 if is_loop else 0) + _loop_depth(child_list))
    return best


def _children_blocks(s):
    if isinstance(s, (ast.For, ast.AsyncFor, ast.While)):
        return [(s.body, True), (s.orelse, False)]
    if isinstance(s, ast.If):
        return [(s.body, False), (s.orelse, False)]
    if isinstance(s, (ast.With, ast.AsyncWith)):
        return [(s.body, False)]
    if isinstance(s, ast.Try):
        return [(s.body, False), (s.orelse, False), (s.finalbody, False)] + [(h.body, False) for h in s.handlers]
    return []


def _halves(node):
    for sub in ast.walk(node):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, (ast.FloorDiv, ast.RShift, ast.Div)):
            return True
        if isinstance(sub, ast.Name) and sub.id in ("mid", "md", "m_", "half"):
            return True
    return False


def _sqrt_marker(node):
    for sub in ast.walk(node):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Pow) and isinstance(sub.right, ast.Constant) \
                and sub.right.value == 0.5:
            return True
        if isinstance(sub, ast.Call):
            f = sub.func
            name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
            if name in ("isqrt", "sqrt"):
                return True
    return False


class PyAnalyzer:
    def __init__(self, source):
        self.source = source
        self.tree = ast.parse(source)
        self.funcs = {}
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.funcs.setdefault(node.name, node)
        self.list_names, self.str_names = set(), set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Assign):
                kind = _value_kind(node.value)
                for t in node.targets:
                    if isinstance(t, ast.Name) and kind:
                        (self.list_names if kind == "list" else self.str_names).add(t.id)
        self.infos = {}
        self._in_progress = set()
        self.has_recursionlimit = "setrecursionlimit" in source

    # ---- costs ----
    def block(self, stmts, fname, loopvars):
        c = CONST
        for s in stmts:
            c = cmax(c, self.stmt(s, fname, loopvars))
        return c

    def stmt(self, s, fname, loopvars):
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return CONST
        if isinstance(s, (ast.For, ast.AsyncFor)):
            factor = self.for_factor(s, loopvars, fname)
            names = [n.id for n in ast.walk(s.target) if isinstance(n, ast.Name)]
            body = self.block(s.body, fname, loopvars + names)
            return cmax(factor * body, self.expr(s.iter, fname), self.block(s.orelse, fname, loopvars))
        if isinstance(s, ast.While):
            factor = self.while_factor(s)
            inner = cmax(self.block(s.body, fname, loopvars), self.expr(s.test, fname))
            return cmax(factor * inner, self.block(s.orelse, fname, loopvars))
        if isinstance(s, ast.If):
            return cmax(self.expr(s.test, fname), self.block(s.body, fname, loopvars),
                        self.block(s.orelse, fname, loopvars))
        if isinstance(s, (ast.With, ast.AsyncWith)):
            return self.block(s.body, fname, loopvars)
        if isinstance(s, ast.Try):
            parts = [self.block(b, fname, loopvars) for b in (s.body, s.orelse, s.finalbody)]
            parts += [self.block(h.body, fname, loopvars) for h in s.handlers]
            return cmax(*parts)
        match = getattr(ast, "Match", None)
        if match is not None and isinstance(s, match):
            return cmax(*[self.block(case.body, fname, loopvars) for case in s.cases])
        return self.expr(s, fname)

    def expr(self, node, fname):
        c = CONST
        for sub in _walk_no_defs(node):
            if isinstance(sub, ast.Call):
                c = cmax(c, self.call_cost(sub, fname))
            elif isinstance(sub, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn)) for op in sub.ops):
                if any(isinstance(x, ast.Name) and x.id in self.list_names for x in sub.comparators):
                    c = cmax(c, N)
            elif isinstance(sub, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                f = CONST
                for g in sub.generators:
                    f = f * self.iter_factor(g.iter, [], fname)
                c = cmax(c, f)
        return c

    def call_cost(self, call, fname):
        f = call.func
        nargs = len(call.args)
        if isinstance(f, ast.Name):
            name = f.id
            if name == fname:
                return CONST
            if name in self.funcs:
                return self.func_cost(name)
            if name == "sorted":
                return NLOGN
            if name in LINEAR_BUILTINS and nargs == 1:
                return N
            if name == "deepcopy":
                return N
            return CONST
        if isinstance(f, ast.Attribute):
            name = f.attr
            if name == "sort":
                return NLOGN
            if name in ("index", "count", "copy", "reverse", "deepcopy"):
                return N
            if name in ("pop", "insert") and nargs >= 1 and isinstance(call.args[0], ast.Constant) \
                    and call.args[0].value == 0:
                return N
            if isinstance(f.value, ast.Name) and f.value.id == "self" and name in self.funcs and name != fname:
                return self.func_cost(name)
        return CONST

    def iter_factor(self, it, loopvars, fname):
        if isinstance(it, ast.Constant):
            return CONST
        if isinstance(it, (ast.Tuple, ast.List, ast.Set)) and all(isinstance(e, ast.Constant) for e in it.elts):
            return CONST
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range":
            args = it.args
            if all(isinstance(a, ast.Constant) for a in args):
                return CONST
            if any(_sqrt_marker(a) for a in args):
                return SQRT
            if len(args) == 3 and isinstance(args[2], ast.Name) and args[2].id in loopvars:
                return LOG                                   # harmonic: sum n/i = n log n
            if len(args) == 1 and isinstance(args[0], ast.Name) and args[0].id in TESTCASE_NAMES:
                return CONST                                 # test-case loop: sum of n is bounded
            return N
        return N

    def for_factor(self, s, loopvars, fname):
        return self.iter_factor(s.iter, loopvars, fname)

    def while_factor(self, s):
        test_names = {n.id for n in ast.walk(s.test) if isinstance(n, ast.Name)}
        for n in ast.walk(s.test):
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult) and isinstance(n.left, ast.Name) \
                    and isinstance(n.right, ast.Name) and n.left.id == n.right.id:
                return SQRT
        for n in _walk_no_defs(ast.Module(body=s.body, type_ignores=[])):
            if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and n.target.id in test_names \
                    and isinstance(n.op, (ast.FloorDiv, ast.Div, ast.RShift, ast.Mult, ast.LShift)) \
                    and isinstance(n.value, ast.Constant) and isinstance(n.value.value, (int, float)) \
                    and (n.value.value >= 2 or isinstance(n.op, (ast.RShift, ast.LShift))):
                return LOG
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.BinOp) \
                    and isinstance(n.value.op, (ast.FloorDiv, ast.RShift)):
                targets = {t.id for t in n.targets if isinstance(t, ast.Name)}
                used = {x.id for x in ast.walk(n.value) if isinstance(x, ast.Name)}
                if targets & test_names or len(used & test_names) >= 2:
                    return LOG                               # x = x // 2  or  mid = (lo + hi) // 2
        return N

    # ---- functions and recursion ----
    def func_cost(self, name):
        if name in self.infos:
            return self.infos[name].cost
        if name in self._in_progress:
            return CONST
        self._in_progress.add(name)
        info = self.analyze_function(self.funcs[name])
        self._in_progress.discard(name)
        self.infos[name] = info
        return info.cost

    def _self_call_count(self, node, fname):
        return sum(1 for c in _walk_no_defs(node) if isinstance(c, ast.Call) and
                   ((isinstance(c.func, ast.Name) and c.func.id == fname) or
                    (isinstance(c.func, ast.Attribute) and c.func.attr == fname and
                     isinstance(c.func.value, ast.Name) and c.func.value.id == "self")))

    def _path_calls(self, stmts, fname, flags):
        total = 0
        for s in stmts:
            if isinstance(s, ast.If):
                total += self._self_call_count(s.test, fname) + max(self._path_calls(s.body, fname, flags),
                                                                    self._path_calls(s.orelse, fname, flags))
            elif isinstance(s, (ast.For, ast.AsyncFor, ast.While)):
                inner = self._path_calls(s.body, fname, flags)
                head = s.iter if isinstance(s, (ast.For, ast.AsyncFor)) else s.test
                total += self._self_call_count(head, fname)
                if inner:
                    is_range = isinstance(s, (ast.For, ast.AsyncFor)) and isinstance(s.iter, ast.Call) and \
                        isinstance(s.iter.func, ast.Name) and s.iter.func.id == "range"
                    if isinstance(s, (ast.For, ast.AsyncFor)) and not is_range:
                        flags.add("traversal")
                        total += inner
                    else:
                        flags.add("loop-branching")
                        total += 2 * inner
            elif isinstance(s, (ast.With, ast.AsyncWith)):
                total += self._path_calls(s.body, fname, flags)
            elif isinstance(s, ast.Try):
                total += max([self._path_calls(s.body, fname, flags)] +
                             [self._path_calls(h.body, fname, flags) for h in s.handlers])
            elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            else:
                total += self._self_call_count(s, fname)
        return total

    def _memoized(self, node):
        for d in node.decorator_list:
            target = d.func if isinstance(d, ast.Call) else d
            name = target.id if isinstance(target, ast.Name) else getattr(target, "attr", "")
            if name in MEMO_DECORATORS:
                return True
        for sub in _walk_no_defs(node):
            if isinstance(sub, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn)) for op in sub.ops):
                if any(isinstance(x, ast.Name) and x.id in ("memo", "cache", "dp", "seen_states") for x in sub.comparators):
                    return True
            if isinstance(sub, ast.Compare) and isinstance(sub.left, ast.Subscript) and \
                    isinstance(sub.left.value, ast.Name) and sub.left.value.id in ("memo", "dp", "cache"):
                return True
        return False

    def analyze_function(self, node):
        info = FunctionInfo(node.name, node.lineno)
        info.loop_depth = _loop_depth(node.body)
        body = self.block(node.body, node.name, [])
        flags = set()
        per_path = self._path_calls(node.body, node.name, flags)
        info.self_calls = per_path
        if per_path == 0:
            info.cost = body
            return info
        calls = [c for c in _walk_no_defs(node) if isinstance(c, ast.Call) and
                 ((isinstance(c.func, ast.Name) and c.func.id == node.name) or getattr(c.func, "attr", None) == node.name)]
        divide = any(_halves(a) for c in calls for a in c.args)
        params = [a.arg for a in node.args.args if a.arg != "self"]
        if self._memoized(node):
            info.recursion = "memoized"
            info.cost = Cx(max(1, len(params))) * body
            info.notes.append("memoised recursion: about (number of states) x (work per state)")
        elif "traversal" in flags:
            info.recursion = "traversal"
            info.cost = cmax(N, body)
            info.notes.append("graph/tree traversal: each vertex once, O(n + m) if a visited check exists")
        elif divide:
            info.recursion = "divide"
            info.cost = master(per_path, body)
        elif per_path >= 2:
            info.recursion = "branching"
            info.cost = EXP
            info.notes.append("branching recursion without memoisation: exponential; consider DP / lru_cache")
        else:
            info.recursion = "linear"
            info.cost = N * body
        if info.recursion in ("linear", "traversal", "memoized") and not self.has_recursionlimit:
            info.notes.append("recursion depth can reach n: call sys.setrecursionlimit or use an explicit stack")
        return info

    # ---- lint ----
    def lint(self):
        notes = set()
        loops = [n for n in ast.walk(self.tree) if isinstance(n, (ast.For, ast.AsyncFor, ast.While))]
        seen = set()
        for loop in loops:
            for sub in _walk_no_defs(ast.Module(body=loop.body, type_ignores=[])):
                if id(sub) in seen:
                    continue
                seen.add(id(sub))
                line = getattr(sub, "lineno", loop.lineno)
                if isinstance(sub, ast.Call):
                    f = sub.func
                    name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
                    if name == "input" and isinstance(f, ast.Name):
                        notes.add((line, "input() in a loop is slow: use sys.stdin.readline or read all input at once"))
                    elif name == "print" and isinstance(f, ast.Name):
                        notes.add((line, "print() in a loop: collect lines and print '\\n'.join(...) once"))
                    elif name in ("pop", "insert") and sub.args and isinstance(sub.args[0], ast.Constant) \
                            and sub.args[0].value == 0:
                        notes.add((line, "list.%s(0) is O(n): use collections.deque" % name))
                    elif name == "deepcopy":
                        notes.add((line, "deepcopy in a loop is very slow"))
                elif isinstance(sub, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn)) for op in sub.ops):
                    for x in sub.comparators:
                        if isinstance(x, ast.Name) and x.id in self.list_names:
                            notes.add((line, "'in %s' scans a list (O(n)): use a set" % x.id))
                elif isinstance(sub, ast.AugAssign) and isinstance(sub.op, ast.Add) and \
                        isinstance(sub.target, ast.Name) and sub.target.id in self.str_names:
                    notes.add((line, "string += in a loop can be quadratic: build a list and join"))
        return sorted(notes)


class PyReport:
    def __init__(self, overall, functions, notes):
        self.overall, self.functions, self.notes = overall, functions, notes

    def as_dict(self):
        return {"estimate": str(self.overall), "functions": [f.as_dict() for f in self.functions],
                "notes": [{"line": l, "message": m} for l, m in self.notes]}


def analyze_python(source):
    a = PyAnalyzer(source)
    for name in a.funcs:
        a.func_cost(name)
    top = [s for s in a.tree.body if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    overall = a.block(top, "<module>", [])
    if overall == CONST and a.infos:
        overall = cmax(*[i.cost for i in a.infos.values()])   # library file without a driver
    notes = a.lint()
    for info in a.infos.values():
        notes += [(info.lineno, "%s: %s" % (info.name, n)) for n in info.notes]
    funcs = sorted(a.infos.values(), key=lambda i: i.lineno)
    return PyReport(overall, funcs, sorted(set(notes)))
