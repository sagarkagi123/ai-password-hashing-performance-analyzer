"""Matplotlib charts. Serial is always blue and parallel always orange."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.tree import plot_tree

SERIAL = "#2a78d6"
PARALLEL = "#eb6834"
REFERENCE = "#8a8a85"


def _figure(title, ylabel, xlabel="", size=(7, 4)):
    figure = Figure(figsize=size, layout="constrained")
    axis = figure.subplots()
    axis.set_title(title, loc="left", fontweight="bold")
    axis.set_ylabel(ylabel)
    axis.set_xlabel(xlabel)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e5e5e2", linewidth=0.8)
    axis.set_axisbelow(True)
    return figure, axis


def _two_bars(title, ylabel, serial, parallel, fmt):
    figure, axis = _figure(title, ylabel, size=(5, 3.6))
    bars = axis.bar(["Serial", "Parallel"], [serial, parallel],
                    color=[SERIAL, PARALLEL], width=0.55)
    axis.bar_label(bars, labels=[fmt(serial), fmt(parallel)], padding=3)
    axis.margins(y=0.15)
    return figure


def time_chart(result):
    return _two_bars("Execution time (lower is better)", "seconds",
                     result["serial_time"], result["parallel_time"],
                     lambda v: f"{v:.4f} s")


def throughput_chart(result):
    figure = _two_bars("Throughput (higher is better)", "hashes per second",
                       result["serial_throughput"], result["parallel_throughput"],
                       lambda v: f"{v:,.0f}")
    figure.axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    return figure


def workload_chart(data, processes, rounds):
    """Serial and parallel time as the number of passwords grows."""
    subset = data[(data["processes"] == processes) & (data["rounds"] == rounds)]
    subset = subset.sort_values("operations")
    figure, axis = _figure(
        f"Time vs workload ({rounds} rounds, {processes} processes)",
        "seconds (log scale)", "number of passwords (log scale)")
    axis.plot(subset["operations"], subset["serial_time"], "o-",
              color=SERIAL, linewidth=2, label="Serial")
    axis.plot(subset["operations"], subset["parallel_time"], "s--",
              color=PARALLEL, linewidth=2, label="Parallel")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.legend(frameon=False)
    return figure


def scaling_chart(data, operations, rounds, metric):
    """Speedup or efficiency against the number of processes."""
    subset = data[(data["operations"] == operations) & (data["rounds"] == rounds)]
    subset = subset.sort_values("processes")
    title = "Speedup" if metric == "speedup" else "Efficiency"
    figure, axis = _figure(
        f"{title} ({operations:,} passwords, {rounds} rounds)",
        title.lower(), "processes")
    x = subset["processes"]
    ideal = x if metric == "speedup" else [1] * len(x)
    axis.plot(x, ideal, ":", color=REFERENCE, linewidth=2, label="Ideal")
    axis.plot(x, subset[metric], "o-", color=PARALLEL, linewidth=2, label="Measured")
    if metric == "speedup":
        axis.axhline(1, color=SERIAL, linewidth=1.5, linestyle="--",
                     label="Serial (1.0)")
    else:
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    axis.set_xticks(list(x))
    axis.set_ylim(bottom=0)
    axis.legend(frameon=False)
    return figure


def winner_map(data, processes):
    """Which mode won for every benchmarked workload."""
    subset = data[data["processes"] == processes]
    figure, axis = _figure(
        f"Faster mode by workload ({processes} processes)",
        "SHA-256 rounds (log scale)", "number of passwords (log scale)")
    for label, color, marker in (("Serial", SERIAL, "o"), ("Parallel", PARALLEL, "s")):
        points = subset[subset["better"] == label]
        axis.scatter(points["operations"], points["rounds"], s=80,
                     color=color, marker=marker, label=f"{label} faster")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    return figure


def confusion_chart(matrix, classes):
    figure, axis = _figure("Confusion matrix (test data)", "actual",
                           "predicted", size=(4.2, 3.6))
    axis.grid(False)
    axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(classes)), classes)
    axis.set_yticks(range(len(classes)), classes)
    highest = max(max(row) for row in matrix)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            axis.text(j, i, str(value), ha="center", va="center", fontsize=14,
                      color="white" if value > highest / 2 else "black")
    return figure


def tree_chart(model, features):
    figure = Figure(figsize=(14, 7), layout="constrained")
    FigureCanvasAgg(figure)  # plot_tree needs a canvas that can measure text
    axis = figure.subplots()
    plot_tree(model, feature_names=features, class_names=list(model.classes_),
              filled=False, rounded=True, impurity=False, fontsize=9, ax=axis)
    axis.set_title("Decision tree (left branch = condition is true)",
                   loc="left", fontweight="bold")
    return figure
