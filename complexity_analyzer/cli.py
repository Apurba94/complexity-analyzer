"""Command-line interface for complexity-analyzer."""
import argparse
import json
import os
import sys

from . import predict, report, timing
from .models import best_fit
from .static_cpp import analyze_cpp
from .static_py import analyze_python


def static_analyze(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        src = fh.read()
    ext = os.path.splitext(path)[1].lower()
    if ext == ".py":
        return analyze_python(src)
    if ext in (".cpp", ".cc", ".cxx", ".c", ".hpp", ".h"):
        return analyze_cpp(src)
    raise ValueError("static analysis supports .py and C/C++ files")


def _fit_and_report(points, args, static=None):
    if len(points) < 3:
        print("need at least 3 measurements, got %d" % len(points), file=sys.stderr)
        return 2
    best, ranking = best_fit(points, intercept=not args.no_overhead)
    prediction = None
    if args.max_n:
        n = int(float(args.max_n))
        t, v = predict.predict_from_fit(best, n, args.tl)
        prediction = (n, t, v)
    if args.json:
        print(json.dumps({"points": points, "best": best.as_dict(), "ranking": [f.as_dict() for f in ranking],
                          "prediction": prediction}, indent=2, default=str))
    else:
        print(report.text_report(points, best, ranking, prediction=prediction))
    if args.html:
        with open(args.html, "w", encoding="utf-8") as fh:
            fh.write(report.html_report(points, best, ranking, prediction=prediction, static=static))
        print("wrote " + args.html, file=sys.stderr)
    return 1 if prediction and prediction[2] == "TLE" else 0


def main(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--max-n", help="predict the time for this input size (e.g. 2e5)")
    common.add_argument("--tl", type=float, help="time limit in seconds for the verdict")
    common.add_argument("--html", help="write an HTML report with a log-log plot")
    common.add_argument("--json", action="store_true")
    common.add_argument("--no-overhead", action="store_true", help="fit t = c f(n) without a constant term")
    ap = argparse.ArgumentParser(prog="complexity-analyzer",
                                 description="Measure, fit and predict the complexity of solutions.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure", parents=[common], help="time a program on growing inputs and fit models")
    m.add_argument("command", help='program to run, e.g. "python sol.py" or "./a.out"')
    m.add_argument("-g", "--gen", default="array",
                   help="built-in generator (%s) or a command with {n} and {seed}" % ", ".join(timing.GENERATORS))
    m.add_argument("-s", "--sizes", default="1000:64000", help="start:stop[:factor] or a comma list")
    m.add_argument("-r", "--repeats", type=int, default=3)
    m.add_argument("--budget", type=float, default=5.0, help="stop growing after a run slower than this")
    m.add_argument("--timeout", type=float, default=60.0)
    m.add_argument("--csv", help="save the measurements")
    m.add_argument("--static", action="store_true", help="also run static analysis on the source file")
    m.add_argument("--source", help="source file for --static (default: last word of the command)")
    f = sub.add_parser("fit", parents=[common], help="fit models to an n,seconds CSV")
    f.add_argument("csv")
    s = sub.add_parser("static", help="estimate complexity from source code (Python or C++)")
    s.add_argument("source")
    s.add_argument("--json", action="store_true")
    p = sub.add_parser("predict", help="rule-of-thumb running time for a complexity and input size")
    p.add_argument("--model", help='e.g. "O(n log n)"')
    p.add_argument("-n", help="input size, e.g. 2e5")
    p.add_argument("--constraints", help='problem constraints text, e.g. "1 <= n <= 2*10^5"')
    p.add_argument("--tl", type=float, default=1.0)
    p.add_argument("--lang", default="cpp", choices=sorted(predict.OPS_PER_SEC))
    t = sub.add_parser("table", help="largest feasible n for each complexity")
    t.add_argument("--tl", type=float, default=1.0)
    t.add_argument("--lang", default="cpp", choices=sorted(predict.OPS_PER_SEC))
    args = ap.parse_args(argv)

    try:
        if args.cmd == "measure":
            sizes = timing.parse_sizes(args.sizes)

            def progress(n, sec):
                print("  n=%-9d %.4fs" % (n, sec), file=sys.stderr)
            points = timing.measure_command(args.command, args.gen, sizes, args.repeats, args.budget,
                                            args.timeout, progress=progress)
            if args.csv:
                timing.write_points(args.csv, points)
            static = None
            if args.static:
                static = static_analyze(args.source or args.command.split()[-1])
                print(report.static_text(static) + "\n")
            return _fit_and_report(points, args, static)
        if args.cmd == "fit":
            return _fit_and_report(timing.read_points(args.csv), args)
        if args.cmd == "static":
            rep = static_analyze(args.source)
            print(json.dumps(rep.as_dict(), indent=2) if args.json else report.static_text(rep))
            return 0
        if args.cmd == "predict":
            if args.constraints:
                cons, main, feasible = predict.advise(args.constraints, args.tl, args.lang)
                print("parsed constraints: " + ", ".join("%s <= %s" % kv for kv in cons.items()))
                if not main:
                    print("no size-like variable found")
                    return 1
                print("main size %s = %d; within %.1fs in %s: %s" % (main[0], main[1], args.tl, args.lang,
                                                                     ", ".join(feasible) or "nothing (needs O(1)?)"))
                if not args.model:
                    return 0
                n = main[1]
            else:
                if not (args.model and args.n):
                    print("give --model and -n, or --constraints", file=sys.stderr)
                    return 2
                n = int(float(args.n))
            sec = predict.estimate_seconds(args.model, n, args.lang)
            v = predict.verdict(sec, args.tl)
            print("%s at n=%d: ~%s operations, ~%.3fs in %s -> %s" % (
                args.model, n, predict.ops_string(sec * predict.rate(args.lang)), sec, args.lang, v))
            return 1 if v == "TLE" else 0
        if args.cmd == "table":
            print("%-14s  max n (%.1fs, %s)" % ("complexity", args.tl, args.lang))
            for model, n in predict.feasibility_table(args.tl, args.lang):
                print("%-14s  %s" % (model, "{:,}".format(n) if n < 10 ** 15 else ">1e15"))
            return 0
    except (ValueError, OSError, timing.CommandFailed) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1
    return 0
