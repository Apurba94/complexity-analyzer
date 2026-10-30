import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

from complexity_analyzer import predict
from complexity_analyzer.cli import main
from complexity_analyzer.models import best_fit
from complexity_analyzer.report import html_report, svg_plot, text_report


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = main(list(argv))
    return rc, out.getvalue(), err.getvalue()


class TestPredict(unittest.TestCase):
    def test_parse_number_forms(self):
        cases = {"2·10^5": 200000, "10^9": 10 ** 9, "2 \\cdot 10^{5}": 200000, "1e5": 100000, "100 000": 100000,
                 "200,000": 200000, "5×10⁵": 500000, "10¹⁸": 10 ** 18, "3*10^4": 30000, "42": 42, "1.5e6": 1500000}
        for text, value in cases.items():
            with self.subTest(text=text):
                self.assertEqual(predict.parse_number(text), value)

    def test_parse_constraints(self):
        c = predict.parse_constraints("The first line contains n and m (1 ≤ n, m ≤ 2·10^5). "
                                      "Then 1 ≤ a_i ≤ 10^9. $1 \\le q \\le 10^5$; |x| <= 1e18")
        self.assertEqual(c["n"], 200000)
        self.assertEqual(c["m"], 200000)
        self.assertEqual(c["a_i"], 10 ** 9)
        self.assertEqual(c["q"], 100000)
        self.assertEqual(c["x"], 10 ** 18)
        self.assertEqual(predict.main_size(c), ("n", 200000))
        self.assertEqual(predict.main_size({"a_i": 10 ** 9, "len": 5000}), ("len", 5000))

    def test_estimates_and_verdicts(self):
        self.assertEqual(predict.verdict(0.2, 1), "OK")
        self.assertEqual(predict.verdict(0.8, 1), "RISKY")
        self.assertEqual(predict.verdict(1.5, 1), "TLE")
        self.assertAlmostEqual(predict.estimate_seconds("O(n)", 3e8, "cpp"), 1.0)
        self.assertEqual(predict.max_n("O(n)", 1, "cpp"), 300000000)
        self.assertEqual(predict.max_n("O(n^2)", 1, "cpp"), 17320)
        self.assertEqual(predict.max_n("O(2^n)", 1, "cpp"), 28)
        feas = predict.feasible_models(200000, 1, "cpp")
        self.assertIn("O(n log^2 n)", feas)
        self.assertNotIn("O(n^2)", feas)
        self.assertLess(predict.max_n("O(n log n)", 1, "py"), predict.max_n("O(n log n)", 1, "cpp"))
        with self.assertRaises(ValueError):
            predict.rate("cobol")

    def test_ops_string(self):
        self.assertEqual(predict.ops_string(123), "123")
        self.assertEqual(predict.ops_string(3.4e9), "3.4e9")


class TestReportsAndCli(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def _csv(self, points):
        path = os.path.join(self.dir, "pts.csv")
        with open(path, "w") as fh:
            fh.write("n,seconds\n" + "".join("%d,%.9f\n" % p for p in points))
        return path

    def test_reports(self):
        pts = [(n, 1e-9 * n * n + 0.01) for n in (1000, 2000, 4000, 8000, 16000)]
        best, ranking = best_fit(pts)
        txt = text_report(pts, best, ranking, prediction=(100000, best.predict(100000), "TLE"))
        self.assertIn("best model: O(n^2)", txt)
        self.assertIn("TLE", txt)
        svg = svg_plot(pts, best)
        self.assertTrue(svg.startswith("<svg"))
        self.assertEqual(svg.count("<circle"), 5)
        page = html_report(pts, best, ranking)
        self.assertIn("<polyline", page)

    def test_cli_fit_predict(self):
        path = self._csv([(n, 2e-9 * n * n) for n in (1000, 2000, 4000, 8000)])
        rc, out, _ = run_cli("fit", path, "--max-n", "1e5", "--tl", "2", "--html", os.path.join(self.dir, "r.html"))
        self.assertEqual(rc, 1)                              # 20 s predicted -> TLE
        self.assertIn("O(n^2)", out)
        self.assertTrue(os.path.exists(os.path.join(self.dir, "r.html")))
        rc, out, _ = run_cli("fit", path, "--json")
        self.assertEqual(json.loads(out)["best"]["model"], "O(n^2)")

    def test_cli_predict_and_table(self):
        rc, out, _ = run_cli("predict", "--model", "O(n log n)", "-n", "2e5", "--lang", "cpp")
        self.assertEqual(rc, 0)
        self.assertIn("OK", out)
        rc, out, _ = run_cli("predict", "--constraints", "1 <= n <= 5000", "--tl", "1")
        self.assertIn("O(n^2)", out)
        self.assertNotIn("O(n^3)", out.split("within")[1])
        rc, out, _ = run_cli("table", "--lang", "py")
        self.assertIn("O(n log n)", out)

    def test_cli_static(self):
        src = os.path.join(self.dir, "s.py")
        with open(src, "w") as fh:
            fh.write("n = int(input())\nfor i in range(n):\n    for j in range(i):\n        pass\n")
        rc, out, _ = run_cli("static", src)
        self.assertIn("O(n^2)", out)
        rc, out, _ = run_cli("static", src, "--json")
        self.assertEqual(json.loads(out)["estimate"], "O(n^2)")

    def test_cli_measure_real_program(self):
        prog = os.path.join(self.dir, "lin.py")
        with open(prog, "w") as fh:
            fh.write("import sys\ndata = sys.stdin.read().split()\nprint(sum(map(int, data[1:])))\n")
        cmd = '"%s" "%s"' % (sys.executable, prog) if os.name == "nt" else "%s %s" % (sys.executable, prog)
        rc, out, err = run_cli("measure", cmd, "--gen", "array", "--sizes", "2000:16000", "--repeats", "1",
                               "--csv", os.path.join(self.dir, "m.csv"))
        self.assertEqual(rc, 0, err)
        self.assertIn("best model", out)
        self.assertEqual(err.count("n="), 4)


if __name__ == "__main__":
    unittest.main()
