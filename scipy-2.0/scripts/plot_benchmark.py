"""Plot the results of the benchmarking."""

import json
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.transforms import offset_copy
import numpy as np
import mpl_tectonic

mpl_tectonic.enable()
plt.style.use("scripts/scipy.mplstyle")

parser = argparse.ArgumentParser(description="Plot the results of the benchmarking.")
parser.add_argument(
    "--save",
    action="store_true",
    help="Save the plot to the figures directory."
)
parser.add_argument(
    "--paper-data",
    action="store_true",
    help="Use the data from the paper, rather than the latest benchmark results.",
)
parser.add_argument(
    "--include-eager",
    action="store_true",
    help="Include eager JAX results in the plot.",
)
args = parser.parse_args()

# Colour blind friendly palette from https://www.nature.com/articles/nmeth.1618
line_styles = {
    "NumPy": {"color": "black", "linestyle": "-", "marker": None, "alpha": 0.5},
    "PyTorch-CPU": {"color": "#56B4E9", "linestyle": "-", "marker": None},
    "PyTorch-GPU": {"color": "#56B4E9", "linestyle": "--", "marker": None},
    "JAX-CPU": {"color": "#D55E00", "linestyle": "-x", "marker": None},
    "JAX-CPU-JIT": {
        "color": "#D55E00",
        "linestyle": "-",
    },
    "JAX-GPU": {"color": "#D55E00", "linestyle": "--x", "marker": None},
    "JAX-GPU-JIT": {
        "color": "#D55E00",
        "linestyle": "--",
    },
    "CuPy": {"color": "#009E73", "linestyle": "--", "marker": None},
}

funcs = {
    "skew": r"\textbf{a)}\; \texttt{skew}",
    "welch": r"\textbf{b)}\; \texttt{welch}",
    "Rotation.mean": r"\textbf{c)}\; \texttt{Rotation}",
}


def format_size(n):
    coefficient, exponent = f"{n:.0e}".split("e")
    factor = "" if coefficient == "1" else rf"{coefficient} \times "
    return rf"$n \approx {factor}10^{{{int(exponent)}}}$"


fig, axes = plt.subplots(1, 3, figsize=(5, 2), sharey=True, layout="constrained")

if args.paper_data:
    data_dir = Path(__file__).parent / "data_paper"
else:
    data_dir = Path(__file__).parent / "data"

for (func, title), ax in zip(funcs.items(), axes):
    ax.set_title(title)
    with open(data_dir / f"{func}_benchmark_timings.jsonl", "r") as f:
        for line in f:
            data = json.loads(line)
            if not args.include_eager and data["backend"] in ["JAX-CPU", "JAX-GPU"]:
                continue
            if data["backend"] == "NumPy":
                numpy_times = data["times"]
                sizes = data["ns"]
                continue
            relative_times = np.array(numpy_times) / np.array(data["times"])
            ax.loglog(numpy_times, relative_times, linewidth=1.2,
                      label=data["backend"] if ax is axes[0] else None,
                      **line_styles[data["backend"]])
    ax.axhline(1, color="black", alpha=0.5, linestyle=":", linewidth=0.8, zorder=1)
    ax.xaxis.set_major_locator(plt.LogLocator(numticks=6))
    ax.minorticks_off()

    top = ax.twiny()
    top.set_xscale("log")
    top.set_xlim(ax.get_xlim())
    top.set_xticks([numpy_times[0], numpy_times[-1]],
                   [format_size(sizes[0]), format_size(sizes[-1])])
    # Align the approximation sign on the left and the base 10 on the right.
    offsets = (("left", -11.5), ("right", 8.5))
    for label, (edge, dx) in zip(top.get_xticklabels(), offsets):
        label.set_ha(edge)
        transform = offset_copy(label.get_transform(), fig, x=dx, units="points")
        label.set_transform(transform)
    top.minorticks_off()

if args.paper_data:
    axes[0].set_yticks([1e-2, 1, 1e2, 1e4])
axes[0].set_ylabel("Speed-up vs. NumPy")
axes[1].set_xlabel("NumPy execution time (s)")
fig.legend(ncols=4 if args.include_eager else 5, loc="outside lower center",
           handlelength=1.6, handletextpad=0.4, columnspacing=1,
           borderaxespad=0.25, borderpad=0)
if args.save:
    plt.savefig(Path(__file__).parent.parent / "src" / "figures" / "benchmark.pdf")
plt.show()
