import unittest

from complexity_analyzer.cx import CONST, EXP, LOG, N, NLOGN, SQRT, Cx, master
from complexity_analyzer.static_cpp import analyze_cpp, classify_for, classify_while, clean
from complexity_analyzer.static_py import analyze_python


def est(src):
    return str(analyze_python(src).overall)


def fn(report, name):
    return next(f for f in report.functions if f.name == name)


class TestCx(unittest.TestCase):
    def test_format_and_order(self):
        self.assertEqual(str(CONST), "O(1)")
        self.assertEqual(str(N * N * LOG), "O(n^2 log n)")
        self.assertEqual(str(N * SQRT), "O(n sqrt n)")
        self.assertEqual(str(SQRT), "O(sqrt n)")
        self.assertEqual(str(N * LOG * LOG), "O(n log^2 n)")
        self.assertEqual(str(EXP), "O(2^n)")
        self.assertLess(NLOGN, N * N)
        self.assertLess(N * N * N, EXP)

    def test_master(self):
        self.assertEqual(master(2, N), NLOGN)
        self.assertEqual(master(1, CONST), LOG)
        self.assertEqual(master(2, CONST), N)
        self.assertEqual(master(1, N), N)
        self.assertEqual(str(master(4, N)), "O(n^2)")


class TestPythonStatic(unittest.TestCase):
    def test_loops(self):
        self.assertEqual(est("n = int(input())\nfor i in range(n):\n    for j in range(n):\n        pass\n"), "O(n^2)")
        self.assertEqual(est("for i in range(n):\n    for c in range(26):\n        pass\n"), "O(n)")
        self.assertEqual(est("for i in range(1, n + 1):\n    for j in range(i, n + 1, i):\n        pass\n"),
                         "O(n log n)")
        self.assertEqual(est("i = 1\nwhile i * i <= n:\n    i += 1\n"), "O(sqrt n)")
        self.assertEqual(est("for d in range(1, int(n ** 0.5) + 1):\n    pass\n"), "O(sqrt n)")

    def test_binary_search_and_halving(self):
        src = ("def bs(a, x):\n    lo, hi = 0, len(a)\n    while lo < hi:\n        mid = (lo + hi) // 2\n"
               "        if a[mid] < x:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo\n"
               "for q in qs:\n    bs(a, q)\n")
        self.assertEqual(est(src), "O(n log n)")
        self.assertEqual(est("while n:\n    n //= 2\n"), "O(log n)")

    def test_builtin_costs(self):
        self.assertEqual(est("a.sort()\n"), "O(n log n)")
        self.assertEqual(est("for x in a:\n    s = sum(a)\n"), "O(n^2)")
        self.assertEqual(est("for x in a:\n    m = max(x, 3)\n"), "O(n)")
        self.assertEqual(est("for _ in range(t):\n    n = int(input())\n    b = sorted(a)\n"), "O(n log n)")

    def test_recursion_kinds(self):
        fib = "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\nprint(fib(30))\n"
        rep = analyze_python(fib)
        self.assertEqual(fn(rep, "fib").recursion, "branching")
        self.assertEqual(str(rep.overall), "O(2^n)")
        memo = "from functools import lru_cache\n@lru_cache(None)\n" + fib.replace("print(fib(30))\n", "")
        self.assertEqual(fn(analyze_python(memo), "fib").recursion, "memoized")
        self.assertEqual(str(analyze_python(memo).overall), "O(n)")
        ms = ("def ms(a):\n    if len(a) <= 1:\n        return a\n    mid = len(a) // 2\n    l = ms(a[:mid])\n"
              "    r = ms(a[mid:])\n    out = []\n    i = j = 0\n    while i < len(l) and j < len(r):\n"
              "        out.append(l[i]); i += 1\n    return out\n")
        rep = analyze_python(ms)
        self.assertEqual(fn(rep, "ms").recursion, "divide")
        self.assertEqual(str(rep.overall), "O(n log n)")
        bsr = ("def f(lo, hi):\n    if lo >= hi:\n        return lo\n    mid = (lo + hi) // 2\n    if ok(mid):\n"
               "        return f(lo, mid)\n    else:\n        return f(mid + 1, hi)\n")
        self.assertEqual(str(analyze_python(bsr).overall), "O(log n)")
        fact = "def fact(n):\n    return 1 if n == 0 else n * fact(n - 1)\n"
        rep = analyze_python(fact)
        self.assertEqual((fn(rep, "fact").recursion, str(rep.overall)), ("linear", "O(n)"))
        self.assertTrue(any("setrecursionlimit" in m for _, m in rep.notes))

    def test_traversal_and_backtracking(self):
        dfs = ("import sys\nsys.setrecursionlimit(10**6)\ndef dfs(u, p):\n    for v in adj[u]:\n        if v != p:\n"
               "            dfs(v, u)\n")
        rep = analyze_python(dfs)
        self.assertEqual(fn(rep, "dfs").recursion, "traversal")
        self.assertEqual(str(rep.overall), "O(n)")
        self.assertFalse(any("setrecursionlimit" in m for _, m in rep.notes))
        perm = ("def go(k):\n    if k == n:\n        return\n    for i in range(n):\n        if not used[i]:\n"
                "            used[i] = True\n            go(k + 1)\n            used[i] = False\n")
        self.assertEqual(fn(analyze_python(perm), "go").recursion, "branching")

    def test_interprocedural(self):
        src = "def work(a):\n    for x in a:\n        pass\ndef main():\n    for q in range(n):\n        work(a)\nmain()\n"
        rep = analyze_python(src)
        self.assertEqual(str(rep.overall), "O(n^2)")
        self.assertEqual(fn(rep, "main").loop_depth, 1)

    def test_lint(self):
        src = ("a = []\ns = ''\nfor i in range(n):\n    x = int(input())\n    if x in a:\n        print(x)\n"
               "    a.pop(0)\n    s += 'x'\n")
        msgs = " | ".join(m for _, m in analyze_python(src).notes)
        for needle in ("sys.stdin", "join", "deque", "use a set", "string +="):
            self.assertIn(needle, msgs)


class TestCppStatic(unittest.TestCase):
    def test_clean(self):
        out = clean('#include <x>\nint a; // c\nauto s = "for (;;)"; /* while(1) */\n')
        self.assertNotIn("for", out)
        self.assertNotIn("while", out)
        self.assertNotIn("include", out)

    def test_classify_headers(self):
        self.assertEqual(classify_for("for (int i = 0; i < n; i++)", [])[0], N)
        self.assertEqual(classify_for("for (int i = 1; i < n; i *= 2)", [])[0], LOG)
        self.assertEqual(classify_for("for (int i = 1; i * i <= n; i++)", [])[0], SQRT)
        self.assertEqual(classify_for("for (int j = i; j <= n; j += i)", ["i"])[0], LOG)
        self.assertEqual(classify_for("for (int b = 0; b < 30; b++)", [])[0], CONST)
        self.assertEqual(classify_for("for (auto &x : v)", [])[0], N)
        self.assertEqual(classify_while("while (lo < hi)", "int mid = (lo + hi) / 2; if (ok(mid)) hi = mid;"), LOG)
        self.assertEqual(classify_while("while (x > 0)", "x /= 10;"), LOG)
        self.assertEqual(classify_while("while (!q.empty())", "q.pop();"), N)

    def test_nested_loops_and_calls(self):
        src = """
#include <bits/stdc++.h>
using namespace std;
int cnt(vector<int>& a) { int s = 0; for (int x : a) s += x; return s; }
int main() {
    ios::sync_with_stdio(false); cin.tie(nullptr);
    int n; cin >> n; vector<int> a(n);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) a[i] += j;
    for (int i = 0; i < n; i++) { cnt(a); }
    sort(a.begin(), a.end());
}
"""
        rep = analyze_cpp(src)
        self.assertEqual(str(rep.overall), "O(n^2)")
        main = next(f for f in rep.functions if f.name == "main")
        self.assertEqual(main.loop_depth, 2)
        self.assertEqual(str(next(f for f in rep.functions if f.name == "cnt").cost), "O(n)")

    def test_cpp_recursion(self):
        fib = "long long fib(int n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\n"
        self.assertEqual(analyze_cpp(fib).functions[0].recursion, "branching")
        ms = ("void ms(int l, int r) { if (r - l < 2) return; int mid = (l + r) / 2; ms(l, mid); ms(mid, r);"
              " for (int i = l; i < r; i++) tmp[i] = a[i]; }\n")
        f = analyze_cpp(ms).functions[0]
        self.assertEqual((f.recursion, str(f.cost)), ("divide", "O(n log n)"))
        dfs = ("int main() { auto dfs = [&](auto self, int u, int p) -> void { for (int v : g[u]) if (v != p) "
               "self(self, v, u); }; dfs(dfs, 0, -1); }\n")
        rep = analyze_cpp(dfs)
        self.assertEqual(next(f for f in rep.functions if f.name == "dfs").recursion, "traversal")
        memo = ("long long go(int i, int j) { if (dp[i][j] != -1) return dp[i][j]; return dp[i][j] = go(i+1, j) + "
                "go(i, j+1); }\n")
        f = analyze_cpp(memo).functions[0]
        self.assertEqual((f.recursion, str(f.cost)), ("memoized", "O(n^2)"))

    def test_cpp_lint(self):
        src = ("int main(){ int n; cin >> n; unordered_map<int,int> m; for(int i=0;i<n;i++) cout << i << endl;"
               " string s; s = s + \"a\"; for (int i = 0; i < v.size() - 1; i++); }")
        msgs = " | ".join(m for _, m in analyze_cpp(src).notes)
        for needle in ("sync_with_stdio", "endl", "anti-hash", "copies the string", "unsigned"):
            self.assertIn(needle, msgs)


if __name__ == "__main__":
    unittest.main()
