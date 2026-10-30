# complexity-analyzer

"Will it pass?" before you submit. `complexity-analyzer` estimates the complexity of a solution in
two independent ways and predicts the verdict against the problem's constraints.

1. **Empirical** – runs your program (any language, any command) on generated inputs of growing size,
   takes the minimum of several runs, and fits eleven models `t(n) = a + c·f(n)` from `O(1)` to
   `O(2^n)` by relative-error least squares. The constant `a` absorbs process start-up; the simplest
   model within 10 % of the best error wins. Log-log slope and doubling ratios are reported too, and
   the fit is extrapolated to the real maximum `n`.
2. **Static** – reads the source:
   * **Python** (AST): loops over `range(expr)` vs constants, halving loops and binary searches
     (`log n`), `while i*i <= n` (`sqrt n`), harmonic `range(i, n, i)` loops (`n log n` total),
     test-case loops, built-ins with hidden cost (`sorted`, `sum`, `list.index`, `pop(0)`, `in list`),
     inlining of your own functions, and recursion classified as linear, divide-and-conquer (master
     theorem), branching (exponential), memoised, or graph traversal.
   * **C++** (brace-aware scanner): the same loop classes, range-for, single-statement loops, `do`,
     STL calls (`sort`, `lower_bound`, `memset`, …), recursive functions and recursive lambdas
     (`self(self, …)`), memoisation via `dp[..] != -1`.
   * **Lint** – slow I/O (`input()` in loops, `cin` without `sync_with_stdio`, `endl`), quadratic
     string building, `unordered_map` anti-hash risk, `.size() - 1` wrap-around, `int` products.
3. **Prediction** – rules of thumb per language (C++ 3·10⁸ simple ops/s … CPython 10⁷), maximum
   feasible `n` per complexity, and a constraints parser that understands `1 ≤ n, m ≤ 2·10^5`,
   `$1 \le q \le 10^{5}$`, `100 000`, `1e18`, `5×10⁵` and HTML entities.

Pure standard library, Python ≥ 3.9.

## Usage

```bash
# measure a compiled or interpreted program; predict n = 2e5 against a 2 s limit, write a plot
python -m complexity_analyzer measure "./a.out" --gen array --sizes 1000:128000 --max-n 2e5 --tl 2 --html report.html
python -m complexity_analyzer measure "python sol.py" --gen "python gen.py {n} {seed}" --static --source sol.py

# fit existing measurements (CSV n,seconds)
python -m complexity_analyzer fit timings.csv --max-n 1e6 --tl 1

# static estimate and lint
python -m complexity_analyzer static sol.py
python -m complexity_analyzer static main.cpp --json

# what is allowed for these constraints?
python -m complexity_analyzer predict --constraints "1 ≤ n ≤ 2·10^5" --tl 1 --lang py
python -m complexity_analyzer predict --model "O(n sqrt n)" -n 2e5 --lang cpp
python -m complexity_analyzer table --tl 2 --lang java
```

Built-in generators: `n`, `array`, `permutation`, `sorted`, `string`, `tree`, `graph` (m = 2n),
`queries`, `matrix`. Exit code 1 means the prediction is TLE (handy in scripts).

### Example output

```
         n       seconds    x prev
      1000      0.031200         -
      2000      0.031900      1.02
      ...
    128000      0.912000      4.01
log-log slope (largest inputs): 1.98
best model: O(n^2)   (overhead 0.0310s, rms relative error 1.4%)
prediction for n=200000: 2.212s  -> TLE
```

## Library

```python
from complexity_analyzer import measure_callable, best_fit, analyze_python, max_n
pts = measure_callable(my_func, lambda n, rng: [rng.random() for _ in range(n)], [1000, 2000, 4000, 8000])
fit, ranking = best_fit(pts)
print(fit.model, fit.predict(10**6))
print(analyze_python(open("sol.py").read()).overall)
print(max_n("O(n log n)", time_limit=1, lang="py"))
```

## Limits

Static analysis is heuristic: it does not know data sizes behind containers or amortised arguments,
so treat it as a second opinion next to the measurement. Measurements are wall-clock times of whole
processes, so use inputs large enough that the program's work dominates start-up.

## Tests

```bash
python -m unittest discover -s tests -t .
```

## License

MIT
