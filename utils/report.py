"""Build a downloadable HTML report (open it in a browser; Ctrl+P saves a PDF)."""

import base64
from datetime import datetime
from html import escape
from io import BytesIO

from utils.visualization import throughput_chart, time_chart


def _image(figure):
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=140)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<img src="data:image/png;base64,{encoded}" alt="chart">'


def _table(rows):
    body = "".join(
        f"<tr><th>{escape(str(k))}</th><td>{escape(str(v))}</td></tr>"
        for k, v in rows)
    return f"<table>{body}</table>"


def metric_rows(result):
    return [
        ("Passwords", f"{result['operations']:,}"),
        ("SHA-256 rounds", result["rounds"]),
        ("Processes", result["processes"]),
        ("Serial time", f"{result['serial_time']:.4f} s"),
        ("Parallel time", f"{result['parallel_time']:.4f} s"),
        ("Speedup", f"{result['speedup']:.3f}"),
        ("Efficiency", f"{result['efficiency']:.1%}"),
        ("Cost", f"{result['cost']:.4f} processor-seconds"),
        ("Overhead", f"{result['overhead']:.4f} processor-seconds"),
        ("Serial throughput", f"{result['serial_throughput']:,.0f} hashes/s"),
        ("Parallel throughput", f"{result['parallel_throughput']:,.0f} hashes/s"),
        ("Faster mode (measured)", result["better"]),
    ]


def build_report(result, machine, prediction=None, bundle=None):
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<title>Performance Report</title><style>",
        "body{font-family:Segoe UI,Arial,sans-serif;max-width:800px;margin:32px auto;",
        "padding:0 16px;color:#1c1c1a}table{border-collapse:collapse;width:100%}",
        "th,td{border:1px solid #ddd;padding:6px 10px;text-align:left}",
        "img{max-width:100%;margin-top:16px}</style></head><body>",
        "<h1>AI-Based Password Hashing Performance Report</h1>",
        f"<p>Generated {datetime.now():%Y-%m-%d %H:%M}</p>",
        "<h2>Computer</h2>", _table(machine.items()),
        "<h2>Measured performance</h2>", _table(metric_rows(result)),
        _image(time_chart(result)), _image(throughput_chart(result)),
    ]
    if prediction and bundle:
        agrees = "Yes" if prediction["prediction"] == result["better"] else "No"
        parts += [
            "<h2>AI recommendation</h2>",
            _table([
                ("Predicted faster mode", prediction["prediction"]),
                ("Agrees with this measurement", agrees),
                ("Model test accuracy", f"{bundle['accuracy']:.1%} "
                 f"on {bundle['test_size']} unseen configurations"),
                ("Baseline accuracy", f"{bundle['baseline_accuracy']:.1%}"),
            ]),
            f"<p>{escape(prediction['explanation'])}</p>",
        ]
        parts += [f"<p><strong>Warning:</strong> {escape(w)}</p>"
                  for w in prediction["warnings"]]
    parts.append("</body></html>")
    return "".join(parts)
