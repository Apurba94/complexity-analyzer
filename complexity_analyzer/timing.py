"""Run programs or Python callables on inputs of growing size and record running times."""
import os
import random
import shlex
import subprocess
import time


class CommandFailed(Exception):
    pass


def geometric_sizes(start, stop, factor=2.0):
    out, n = [], float(start)
    while n <= stop:
        out.append(int(round(n)))
        n = max(n * factor, n + 1)
    return sorted(set(out))


def parse_sizes(spec):
    """'1000:64000' (doubling), '1000:64000:1.5', or an explicit list '10,20,40'."""
    if ":" in spec:
        parts = spec.split(":")
        factor = float(parts[2]) if len(parts) > 2 else 2.0
        return geometric_sizes(int(float(parts[0])), int(float(parts[1])), factor)
    return sorted({int(float(x)) for x in spec.split(",") if x.strip()})


# ---- built-in input generators: (n, rng) -> stdin text ----
def gen_n(n, rng):
    return "%d\n" % n


def gen_array(n, rng):
    return "%d\n%s\n" % (n, " ".join(str(rng.randint(1, 10 ** 9)) for _ in range(n)))


def gen_permutation(n, rng):
    p = list(range(1, n + 1))
    rng.shuffle(p)
    return "%d\n%s\n" % (n, " ".join(map(str, p)))


def gen_sorted(n, rng):
    return "%d\n%s\n" % (n, " ".join(map(str, sorted(rng.randint(1, 10 ** 9) for _ in range(n)))))


def gen_string(n, rng):
    return "%d\n%s\n" % (n, "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(n)))


def gen_tree(n, rng):
    lines = ["%d" % n] + ["%d %d" % (rng.randint(1, v - 1), v) for v in range(2, n + 1)]
    return "\n".join(lines) + "\n"


def gen_graph(n, rng):
    m = min(2 * n, n * (n - 1) // 2)
    edges = set()
    while len(edges) < m:
        u, v = rng.randint(1, n), rng.randint(1, n)
        if u != v:
            edges.add((min(u, v), max(u, v)))
    return "%d %d\n%s\n" % (n, m, "\n".join("%d %d" % e for e in edges))


def gen_queries(n, rng):
    a = " ".join(str(rng.randint(1, 10 ** 9)) for _ in range(n))
    qs = []
    for _ in range(n):
        l = rng.randint(1, n)
        qs.append("%d %d" % (l, rng.randint(l, n)))
    return "%d %d\n%s\n%s\n" % (n, n, a, "\n".join(qs))


def gen_matrix(n, rng):
    return "%d\n%s\n" % (n, "\n".join(" ".join(str(rng.randint(0, 9)) for _ in range(n)) for _ in range(n)))


GENERATORS = {"n": gen_n, "array": gen_array, "permutation": gen_permutation, "sorted": gen_sorted,
              "string": gen_string, "tree": gen_tree, "graph": gen_graph, "queries": gen_queries,
              "matrix": gen_matrix}


def _split(cmd):
    return cmd if os.name == "nt" else shlex.split(cmd)


def external_generator(template, timeout=60):
    """Generator from a command line with {n} and {seed} placeholders, e.g. 'python gen.py {n} {seed}'."""
    def gen(n, rng):
        seed = rng.randint(0, 2 ** 31 - 1)
        r = subprocess.run(_split(template.format(n=n, seed=seed)), capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            raise CommandFailed("generator failed for n=%d: %s" % (n, r.stderr.strip()[:200]))
        return r.stdout
    return gen


def get_generator(spec):
    if spec in GENERATORS:
        return GENERATORS[spec]
    if "{n}" in spec:
        return external_generator(spec)
    raise ValueError("unknown generator %r (built-ins: %s, or a command with {n})" % (spec, ", ".join(GENERATORS)))


def run_command(cmd, stdin_text, timeout=None):
    start = time.perf_counter()
    try:
        r = subprocess.run(_split(cmd), input=stdin_text, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise CommandFailed("timed out after %ss" % timeout)
    elapsed = time.perf_counter() - start
    if r.returncode != 0:
        raise CommandFailed("exit code %d: %s" % (r.returncode, r.stderr.strip()[:300]))
    return elapsed


def time_command(cmd, stdin_text, repeats=3, timeout=None):
    """Minimum wall time of several runs (the minimum is the least noisy estimator)."""
    return min(run_command(cmd, stdin_text, timeout) for _ in range(max(1, repeats)))


def time_callable(fn, arg, repeats=3):
    best = float("inf")
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        fn(arg)
        best = min(best, time.perf_counter() - start)
    return best


def measure(run_one, make_input, sizes, repeats=3, budget=None, seed=1, progress=None):
    """run_one(input, repeats) -> seconds. Stops after the first size slower than `budget` seconds."""
    points = []
    for n in sizes:
        data = make_input(n, random.Random(seed * 1000003 + n))
        t = run_one(data, repeats)
        points.append((n, t))
        if progress:
            progress(n, t)
        if budget is not None and t > budget:
            break
    return points


def measure_command(cmd, generator, sizes, repeats=3, budget=None, timeout=None, seed=1, progress=None):
    gen = get_generator(generator) if isinstance(generator, str) else generator
    return measure(lambda data, r: time_command(cmd, data, r, timeout), gen, sizes, repeats, budget, seed, progress)


def measure_callable(fn, make_arg, sizes, repeats=3, budget=None, seed=1, progress=None):
    return measure(lambda arg, r: time_callable(fn, arg, r), make_arg, sizes, repeats, budget, seed, progress)


def read_points(path):
    """CSV with columns n,t (header optional)."""
    pts = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = [p.strip() for p in line.replace(";", ",").split(",")]
            if len(parts) < 2:
                continue
            try:
                pts.append((int(float(parts[0])), float(parts[1])))
            except ValueError:
                continue
    return pts


def write_points(path, points):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("n,seconds\n")
        for n, t in points:
            fh.write("%d,%.9f\n" % (n, t))
