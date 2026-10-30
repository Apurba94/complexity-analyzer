"""complexity-analyzer: empirical and static complexity analysis for competitive programming."""
from .cx import Cx
from .models import NAMES, Fit, best_fit, complexity_function, doubling_ratios, fit_model, loglog_slope, rank
from .predict import (estimate_seconds, feasibility_table, feasible_models, max_n, parse_constraints,
                      parse_number, verdict)
from .static_cpp import analyze_cpp
from .static_py import analyze_python
from .timing import geometric_sizes, measure_callable, measure_command, parse_sizes

__version__ = "0.1.0"
