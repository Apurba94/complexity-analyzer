"""Text and HTML/SVG reports for measurements and fits."""
import html
import math

from .models import doubling_ratios, loglog_slope


def text_report(points, best, ranking, top=5, prediction=None):
    lines = ["%10s  %12s  %8s" % ("n", "seconds", "x prev")]
    ratios = {n: r for n, _, r in doubling_ratios(points)}
    for n, t in sorted(points):
        r = ratios.get(n)
        lines.append("%10d  %12.6f  %8s" % (n, t, "%.2f" % r if r else "-"))
    slope = loglog_slope(points)
    lines.append("")
    if slope is not None:
        lines.append("log-log slope (largest inputs): %.2f" % slope)
    lines.append("best model: %s   (overhead %.4fs, rms relative error %.1f%%)" %
                 (best.model, best.a, 100 * best.error))
    lines.append("ranking:")
    for f in ranking[:top]:
        err = "inf" if math.isinf(f.error) else "%.1f%%" % (100 * f.error)
        lines.append("  %-14s error %s" % (f.model, err))
    if prediction:
        n, t, v = prediction
        lines.append("prediction for n=%d: %.3fs%s" % (n, t, "  -> " + v if v else ""))
    return "\n".join(lines)


def svg_plot(points, fit=None, width=640, height=400, title="running time"):
    pts = [(n, t) for n, t in points if n > 0 and t > 0]
    if not pts:
        return "<svg xmlns='http://www.w3.org/2000/svg' width='%d' height='%d'></svg>" % (width, height)
    ml, mr, mt, mb = 60, 20, 30, 45
    xs = [math.log10(n) for n, _ in pts]
    ys = [math.log10(t) for _, t in pts]
    curve = []
    if fit is not None:
        lo, hi = min(n for n, _ in pts), max(n for n, _ in pts)
        for k in range(41):
            n = lo * (hi / lo) ** (k / 40) if hi > lo else lo
            t = fit.predict(n)
            if t > 0:
                curve.append((math.log10(n), math.log10(t)))
        ys += [y for _, y in curve]
    x0, x1 = math.floor(min(xs)), math.ceil(max(xs))
    y0, y1 = math.floor(min(ys)), math.ceil(max(ys))
    x1 = x1 if x1 > x0 else x0 + 1
    y1 = y1 if y1 > y0 else y0 + 1

    def px(x):
        return ml + (x - x0) / (x1 - x0) * (width - ml - mr)

    def py(y):
        return height - mb - (y - y0) / (y1 - y0) * (height - mt - mb)
    out = ["<svg xmlns='http://www.w3.org/2000/svg' width='%d' height='%d' font-family='sans-serif' font-size='11'>"
           % (width, height),
           "<rect width='100%' height='100%' fill='white'/>",
           "<text x='%d' y='18' font-size='13'>%s</text>" % (ml, html.escape(title))]
    for e in range(x0, x1 + 1):
        out.append("<line x1='%.1f' y1='%d' x2='%.1f' y2='%d' stroke='#ddd'/>" % (px(e), mt, px(e), height - mb))
        out.append("<text x='%.1f' y='%d' text-anchor='middle'>1e%d</text>" % (px(e), height - mb + 16, e))
    for e in range(y0, y1 + 1):
        out.append("<line x1='%d' y1='%.1f' x2='%d' y2='%.1f' stroke='#ddd'/>" % (ml, py(e), width - mr, py(e)))
        out.append("<text x='%d' y='%.1f' text-anchor='end'>1e%ds</text>" % (ml - 6, py(e) + 4, e))
    out.append("<text x='%d' y='%d' text-anchor='middle'>n</text>" % ((width + ml) // 2, height - 8))
    if curve:
        out.append("<polyline fill='none' stroke='#d62728' stroke-width='2' points='%s'/>" %
                   " ".join("%.1f,%.1f" % (px(x), py(y)) for x, y in curve))
        out.append("<text x='%d' y='%d' fill='#d62728'>%s</text>" % (width - mr - 150, mt + 14,
                                                                    html.escape("fit: " + fit.model)))
    for x, y in zip(xs, [math.log10(t) for _, t in pts]):
        out.append("<circle cx='%.1f' cy='%.1f' r='4' fill='#1f77b4'/>" % (px(x), py(y)))
    out.append("</svg>")
    return "\n".join(out)


def html_report(points, best, ranking, title="Complexity report", prediction=None, static=None):
    rows = "".join("<tr><td>%d</td><td>%.6f</td></tr>" % (n, t) for n, t in sorted(points))
    fits = "".join("<tr><td>%s</td><td>%s</td></tr>" % (html.escape(f.model),
                                                       "inf" if math.isinf(f.error) else "%.2f%%" % (100 * f.error))
                   for f in ranking)
    pred = ""
    if prediction:
        n, t, v = prediction
        pred = "<p>Prediction for n = %d: <b>%.3f s</b> %s</p>" % (n, t, html.escape(v or ""))
    stat = ""
    if static:
        stat = "<h2>Static analysis</h2><p>Estimate: <b>%s</b></p><ul>%s</ul>" % (
            html.escape(str(static.overall)),
            "".join("<li>line %d: %s</li>" % (l, html.escape(m)) for l, m in static.notes))
    return ("<!doctype html><html><head><meta charset='utf-8'><title>%s</title><style>body{font-family:sans-serif;"
            "max-width:760px;margin:2em auto}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:3px 8px}"
            "</style></head><body><h1>%s</h1><p>Best model: <b>%s</b> (rms relative error %.2f%%)</p>%s%s"
            "<h2>Measurements</h2><table><tr><th>n</th><th>seconds</th></tr>%s</table>"
            "<h2>Model ranking</h2><table><tr><th>model</th><th>error</th></tr>%s</table>%s</body></html>"
            % (html.escape(title), html.escape(title), html.escape(best.model), 100 * best.error, pred,
               svg_plot(points, best, title=title), rows, fits, stat))


def static_text(report):
    lines = ["overall estimate: %s" % report.overall, ""]
    for f in report.functions:
        rec = " [%s recursion]" % f.recursion if f.recursion else ""
        lines.append("  %-20s %-16s loop depth %d%s" % (f.name, f.cost, f.loop_depth, rec))
    if report.notes:
        lines.append("")
        lines.append("notes:")
        for line, msg in report.notes:
            lines.append("  %s%s" % ("line %d: " % line if line else "", msg))
    return "\n".join(lines)
