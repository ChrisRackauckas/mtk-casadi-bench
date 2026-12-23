#!/usr/bin/env python3
"""Turn output/results/results.csv into output/results/table.md and output/results/plot.png.

    .venv/bin/python scripts/table.py [output/results/results.csv]

Needs matplotlib: .venv/bin/pip install matplotlib (or the package's `figures` extra).

Several rounds of the same (N, variant) are reduced to their median; a min–max column next to each
variant gives the smallest and largest of them, where there is more than one. The compile cost is the
build plus the first solve; only rows with an empty cache count (cache = cold: casadi's kernel
cache, Julia 1.14's code cache; n/a for Julia 1.13), since that is the cost of the first run. A run that hit the time cap has no breakdown: its compile
cost is shown as a lower bound ">1800 s" and it has no steady-state numbers.

The warm table has the build plus the first solve of the runs whose cache already held the code
for the same N: rounds 2 and later share one cache per variant, so these are the runs from round 3
on (round 1 has a cache of its own that is thrown away). Runs without a cache (n/a: Julia 1.13, or
JULIA_OBJCACHE=0) are shown there marked "(no cache)".

The saddle variants (saddle/, a 2D mesh) get tables of their own, by grid size g, and a plot of
their own, saddle_plot.png, of the five that have a colour in ALL_SADDLE.
"""

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SOURCE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "output/results/results.csv"
OUT = SOURCE.parent

# categorical colours from the reference palette (the eight validated together), plus a marker each
# as a second encoding. Only the variants that appear in the CSV are shown, in this order. Variants
# without a colour (None) are in the tables but not in the plot, which shows six.
ALL_VARIANTS = [
    ("casadi", "CasADi (C kernels)", "#257de0", "o"),
    ("julia_kernel", "Julia kernel (ForwardDiff + KLU)", None, None),
    ("julia_kernel_block", "Julia kernel, block LU", "#00b894", "^"),
    ("julia_kernel_fbdf", "Julia kernel, FBDF", None, None),
    ("julia_kernel_fbdf_block", "Julia kernel, FBDF, block LU", "#f47230", "s"),
    ("mtk_rodas5p", "MTK, Rodas5P", None, None),
    ("mtk_fbdf", "MTK, FBDF", None, None),
    ("casadi_jl_rodas5p", "CasADi from Julia, Rodas5P", None, None),
    ("casadi_jl_fbdf", "CasADi from Julia, FBDF", None, None),
    ("casadi_jl_rodas5p_block", "CasADi from Julia, Rodas5P, block LU", None, None),
    ("casadi_jl_fbdf_block", "CasADi from Julia, FBDF, block LU", "#ec4647", "h"),
    ("mtk_rodas5p_block", "MTK, Rodas5P, block LU", None, None),
    ("mtk_fbdf_block", "MTK, FBDF, block LU", None, None),
    ("mtk_fbdf_fd", "MTK, FBDF, finite-difference Jacobian", None, None),
    ("mtk_fbdf_fd_block", "MTK, FBDF, finite-difference Jacobian, block LU", "#8e5bd8", "D"),
    ("mtk_array", "Array kernel in MTK wrapper, DNordsieckBDF, block LU", "#008a17", "p"),
    ("mtk_array_klu", "Array kernel in MTK wrapper, DNordsieckBDF, KLU", None, None),
]
VARIANTS = ALL_VARIANTS
# the saddle form, by grid size g: tables only
ALL_SADDLE = [
    ("saddle_kernel_fbdf", "kernel, FBDF", "#257de0", "o"),
    ("saddle_kernel_fbdf_schur", "kernel, FBDF, Schur complement", "#00b894", "^"),
    ("saddle_casadi_fbdf", "CasADi from Julia, FBDF", None, None),
    ("saddle_casadi_fbdf_schur", "CasADi from Julia, FBDF, Schur complement", "#ec4647", "h"),
    ("saddle_mtk_fbdf", "MTK, FBDF, finite-difference Jacobian", "#8e5bd8", "D"),
    ("saddle_mtk_dnordsieck", "MTK, DAE, DNordsieckBDF, finite-difference Jacobian", None, None),
    ("saddle_yaml_fbdf", "CasADi from Julia, YAML mesh, FBDF", None, None),
    ("saddle_yaml_fbdf_schur", "CasADi from Julia, YAML mesh, FBDF, Schur complement", None, None),
    ("saddle_kernel_rodas5p", "kernel, Rodas5P", None, None),
    ("saddle_kernel_rodas5p_schur", "kernel, Rodas5P, Schur complement", "#f47230", "s"),
    ("saddle_casadi_rodas5p", "CasADi from Julia, Rodas5P", None, None),
    ("saddle_casadi_rodas5p_schur", "CasADi from Julia, Rodas5P, Schur complement", None, None),
    ("saddle_mtk_rodas5p", "MTK, Rodas5P, finite-difference Jacobian", None, None),
    ("saddle_yaml_rodas5p", "CasADi from Julia, YAML mesh, Rodas5P", None, None),
    ("saddle_yaml_rodas5p_schur", "CasADi from Julia, YAML mesh, Rodas5P, Schur complement", None, None),
]
SHORT = {"casadi": "CasADi", "julia_kernel": "Julia kernel", "julia_kernel_block": "Julia kernel block",
         "julia_kernel_fbdf": "Julia kernel FBDF", "julia_kernel_fbdf_block": "Julia kernel FBDF block", "mtk_rodas5p": "MTK Rodas5P",
         "mtk_fbdf": "MTK FBDF", "casadi_jl_rodas5p": "CasADi-Julia Rodas5P",
         "casadi_jl_fbdf": "CasADi-Julia FBDF",
         "casadi_jl_rodas5p_block": "CasADi-Julia Rodas5P block",
         "casadi_jl_fbdf_block": "CasADi-Julia FBDF block",
         "mtk_rodas5p_block": "MTK Rodas5P block", "mtk_fbdf_block": "MTK FBDF block",
         "mtk_fbdf_fd": "MTK FBDF fd", "mtk_fbdf_fd_block": "MTK FBDF fd block",
         "mtk_array": "Array kernel DNordsieckBDF block",
         "mtk_array_klu": "Array kernel DNordsieckBDF KLU",
         "saddle_kernel_fbdf": "kernel FBDF", "saddle_kernel_fbdf_schur": "kernel FBDF Schur",
         "saddle_casadi_fbdf_schur": "CasADi-Julia FBDF Schur", "saddle_mtk_fbdf": "MTK FBDF fd",
         "saddle_kernel_rodas5p_schur": "kernel Rodas5P Schur"}
LABEL_GAP = 10  # least vertical distance between the direct labels at the lines' ends [points]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def load():
    rows = []
    with SOURCE.open() as handle:
        for row in csv.DictReader(handle):
            for key in ("n", "round", "steps", "rejected"):
                row[key] = int(row[key]) if row[key] else None
            for key in ("us_per_step", "flight_s", "build_s", "first_s", "wall_s", "load1"):
                row[key] = float(row[key]) if row[key] else None
            rows.append(row)
    return rows


def collect(rows):
    """{(variant, n): {metric: [values over rounds]}}, the timeout cap per (variant, n), and the
    (variant, n) whose runs had no cache."""
    data, timeouts, nocache = defaultdict(lambda: defaultdict(list)), {}, set()
    shared = set()  # (variant, n) that already ran with the shared cache (round 2 on)
    for row in sorted(rows, key=lambda r: r["round"]):
        key = (row["variant"], row["n"])
        if row["round"] >= 2 and not row["status"].startswith("skipped"):
            if key in shared and row["status"] == "ok":
                data[key]["warm_s"].append(row["build_s"] + row["first_s"])
                if row["cache"] == "n/a":
                    nocache.add(key)
            shared.add(key)
        if row["status"] == "timeout":
            timeouts[key] = row["wall_s"]
        if row["status"] != "ok":
            continue
        for metric in ("steps", "us_per_step", "flight_s"):
            data[key][metric].append(row[metric])
        if row["cache"] != "warm":  # the compile cost and its parts: the first run's only
            data[key]["compile_s"].append(row["build_s"] + row["first_s"])
            data[key]["build_s"].append(row["build_s"])
            data[key]["first_s"].append(row["first_s"])
    return data, timeouts, nocache


def median(data, variant, n, metric):
    values = data.get((variant, n), {}).get(metric)
    return statistics.median(values) if values else None


def fmt(value, digits=3):
    return "–" if value is None else f"{value:.{digits}g}"


def value_range(data, variant, n, metric, digits=3):
    """"min … max" of the rounds, or "" with fewer than two."""
    values = data.get((variant, n), {}).get(metric) or []
    if len(values) < 2:
        return ""
    return f"{fmt(min(values), digits)} … {fmt(max(values), digits)}"


def saddle_states(g):
    """The states of the saddle of grid size g: 6 per free node, the (g - 2)² inner corners and the
    (g - 1)² centres."""
    return 6 * ((g - 2) ** 2 + (g - 1) ** 2)


def table(data, timeouts, ns, title, metric, digits=3, bound=False, nocache=(), variants=None,
          size="N", states=lambda n: 6 * n):
    variants = VARIANTS if variants is None else variants
    # a min–max column next to each variant, when any of its cells has more than one round
    ranged = [any(len(data.get((variant, n), {}).get(metric) or []) > 1 for n in ns)
              for variant, *_ in variants]
    header, align = [size, "states"], ["---:", "---:"]
    for (variant, label, *_), has_range in zip(variants, ranged):
        header.append(label)
        align.append("---:")
        if has_range:
            header.append("min–max")
            align.append("---:")
    lines = [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    for n in ns:
        cells = []
        for (variant, *_), has_range in zip(variants, ranged):
            value = median(data, variant, n, metric)
            if value is None and bound and (variant, n) in timeouts:
                cells.append(f">{timeouts[(variant, n)]:.0f} (timeout)")
            elif value is None and (variant, n) in timeouts:
                cells.append("timeout")
            else:
                cells.append(fmt(value, digits)
                             + (" (no cache)" if value is not None and (variant, n) in nocache
                                else ""))
            if has_range:
                cells.append(value_range(data, variant, n, metric, digits))
        lines.append(f"| {n} | {states(n):,} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def saddle_tables(data, timeouts, nocache, grids, saddle):
    def one(title, metric, digits, **kwargs):
        return table(data, timeouts, grids, title, metric, digits, variants=saddle, size="g",
                     states=saddle_states, **kwargs)
    text = [
        "## Saddle form", "",
        "g is the grid size of the saddle form (saddle/): g × g corner nodes and (g - 1)² centres, "
        "the boundary corners fixed; 6 states per free node. KLU for all, on the whole matrix or on its "
        "Schur complement (saddle/schur_klu.jl).", "",
        one("Time per step [µs] (saddle)", "us_per_step", 4),
        one("Steps in the 5 s flight (saddle)", "steps", 5),
        one("Flight time [s] (saddle)", "flight_s", 3),
        one("Compile cost [s] (saddle; build + first solve, with an empty code cache)",
            "compile_s", 3, bound=True),
    ]
    if any("warm_s" in data.get((v[0], g), {}) for v in saddle for g in grids):
        text.append(one("Build + first solve with a warm cache [s] (saddle)", "warm_s", 3,
                        nocache=nocache))
    return text


def write_table(rows, data, timeouts, nocache, ns, grids=(), saddle=()):
    rounds = sorted({row["round"] for row in rows})
    loads = [row["load1"] for row in rows if row["load1"] is not None]
    text = [
        "# Results", "",
        f"{len(rounds)} round(s); medians over rounds, and their smallest and largest value in the "
        "min–max column next to each variant where there is more than one. Machine load average at the start of a run: "
        f"{min(loads):.1f}–{max(loads):.1f}. One core and one thread per run, tolerance 1e-6.", "",
        "N is the number of point masses in the chain (6N states). A timeout is a run that hit a "
        "cap: on its build and first solve (COMPILE_TIMEOUT) or in total, so it has no "
        "steady-state numbers.", "",
    ]
    if VARIANTS:
        text += chain_tables(data, timeouts, nocache, ns)
    if saddle:
        text += saddle_tables(data, timeouts, nocache, grids, saddle)
    (OUT / "table.md").write_text("\n".join(text))


def chain_tables(data, timeouts, nocache, ns):
    text = [
        table(data, timeouts, ns, "Time per step [µs] (steady state, minimum of 20 repeats)",
              "us_per_step", 4),
        table(data, timeouts, ns, "Steps in the 5 s flight", "steps", 5),
        table(data, timeouts, ns,
              "Flight time [s] (steps × time per step; the integration cost of one 5 s flight)",
              "flight_s", 3),
        table(data, timeouts, ns,
              "Compile cost [s] (build + first solve; with an empty kernel or code cache)",
              "compile_s", 3, bound=True),
        table(data, timeouts, ns, "– of which build [s]", "build_s", 3),
        table(data, timeouts, ns, "– of which first solve [s]", "first_s", 3),
    ]
    if any("warm_s" in metrics for metrics in data.values()):
        text.append(table(data, timeouts, ns,
                          "Build + first solve with a warm cache [s] (from round 3 on: the cache "
                          "holds the code for the same N)", "warm_s", 3, nocache=nocache))
    return text


def style(axis, title, ylabel, xlabel="masses N"):
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_title(title, loc="left", fontsize=11, color=TEXT)
    axis.set_xlabel(xlabel, color=MUTED)
    axis.set_ylabel(ylabel, color=MUTED)
    axis.grid(True, which="major", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID)


def spread(values, gap):
    """`values` (sorted) moved apart to at least `gap`, as little and as evenly as can be."""
    placed = list(values)
    if not placed:  # no labels, as with a single N
        return placed
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + gap)
    shift = sum(p - v for p, v in zip(placed, values)) / len(values)
    placed = [p - shift for p in placed]
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + gap)
    return placed


def label_ends(figure, axis, ends):
    """Direct labels for the lines, in one column right of the panel, at the height of each line's
    end and moved apart where they would overlap, each tied to its line's end by a thin leader in
    the line's colour. Lines that end at a smaller N (runs that timed out) are labelled in the
    same column, so no label sits on the lines. Returns the labels, to remove them for a redraw."""
    figure.canvas.draw()  # fixes the limits and the layout, so that data maps to pixels
    gap = LABEL_GAP * figure.dpi / 72
    order = sorted((axis.transData.transform((x, y))[1], variant, x, y, color)
                   for variant, x, y, color in ends)
    to_axes = axis.transAxes.inverted()
    labels = []
    for (pixel, variant, x, y, color), placed in zip(order, spread([o[0] for o in order], gap)):
        height = to_axes.transform((0, placed))[1]
        labels.append(axis.annotate(
            SHORT[variant], (x, y), xytext=(1.03, height), textcoords="axes fraction",
            fontsize=8, color=TEXT, va="center", annotation_clip=False,
            arrowprops=dict(arrowstyle="-", color=color, linewidth=0.8, alpha=0.6,
                            relpos=(0, 0.5), shrinkA=4, shrinkB=5)))  # to the label's left middle
    return labels


CHAIN_TITLE = "Chain of N point masses, 5 s flight at tolerance 1e-6, one core"


def plot(data, timeouts, ns, variants=None, xlabel="masses N", suptitle=CHAIN_TITLE,
         filename="plot.png", size_ticks=False):
    """Time per step, flight time and compile cost against N (or g), of the `variants` (by default
    the chain's) that have a colour, into OUT / filename. With `size_ticks`, the x axis is labelled
    at the sizes in `ns` only (for a range of about one decade, as the saddle's grid sizes)."""
    variants = [v for v in (VARIANTS if variants is None else variants) if v[2] is not None]
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.2), facecolor="white")
    panels = [("us_per_step", "Time per step", "µs per step"),
              ("flight_s", "Flight time (steps × time per step)", "seconds per 5 s flight"),
              ("compile_s", "Compile cost (build + first solve)", "seconds")]
    ends = {}
    for axis, (metric, title, ylabel) in zip(axes, panels):
        style(axis, title, ylabel, xlabel)
        if size_ticks:
            axis.set_xticks(ns, [str(n) for n in ns])
            axis.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ends[axis] = []
        for variant, label, color, marker in variants:
            points = [(n, median(data, variant, n, metric)) for n in ns]
            points = [(n, v) for n, v in points if v is not None]
            if points:
                x, y = zip(*points)
                axis.plot(x, y, color=color, marker=marker, markersize=7, linewidth=2,
                          markeredgecolor="white", markeredgewidth=1.5, label=label)
                if len(ns) > 1:  # direct label at the line's end
                    ends[axis].append((variant, x[-1], y[-1], color))
        if metric == "compile_s":  # runs that hit the cap: only a lower bound, no breakdown
            at = defaultdict(list)
            for (name, n), cap in timeouts.items():
                if any(v[0] == name for v in variants):  # plotted variants only
                    at[(n, cap)].append(name)
            for (n, cap), names in at.items():
                for i, name in enumerate(names):
                    _, _, color, marker = next(v for v in variants if v[0] == name)
                    axis.plot([n * 1.12 ** (i - (len(names) - 1) / 2)], [cap], marker="^",
                              markersize=11, color=color, markeredgecolor=TEXT,
                              markeredgewidth=1.2, linestyle="none")
                axis.annotate("timeout: " + " and ".join(SHORT[v] for v in names)
                              + f",\n> {cap:.0f} s", (n, cap), xytext=(0, 14),
                              textcoords="offset points", fontsize=8, color=TEXT, ha="center")
        axis.margins(x=0.08, y=0.15)
        low, high = axis.get_ylim()
        if size_ticks and high / low < 30:  # about one decade: plain numbers, not 4 × 10^0
            plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
            axis.yaxis.set_major_formatter(plain)
            axis.yaxis.set_minor_formatter(plain)
    handles, labels = axes[0].get_legend_handles_labels()  # below the panels, clear of the lines
    figure.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", labelcolor=TEXT,
                  ncol=min(4, len(labels)))
    figure.suptitle(suptitle, x=0.01, ha="left", fontsize=12, color=TEXT)
    bottom = 0.04 + 0.035 * -(-len(labels) // 4)  # room for the legend's rows
    figure.tight_layout(rect=(0, bottom, 1, 0.95))
    labels = [label for axis in axes for label in label_ends(figure, axis, ends[axis])]
    figure.tight_layout(rect=(0, bottom, 1, 0.95))  # again, to make room for the labels
    for label in labels:  # and place them again, for the panels' new size
        label.remove()
    for axis in axes:
        label_ends(figure, axis, ends[axis])
    figure.savefig(OUT / filename, dpi=150)


def main():
    global VARIANTS
    rows = load()
    present = {row["variant"] for row in rows}
    VARIANTS = [v for v in ALL_VARIANTS if v[0] in present]
    saddle = [v for v in ALL_SADDLE if v[0] in present]
    data, timeouts, nocache = collect(rows)
    is_saddle = {v[0] for v in ALL_SADDLE}
    ns = sorted({row["n"] for row in rows if row["variant"] not in is_saddle})
    grids = sorted({row["n"] for row in rows if row["variant"] in is_saddle})
    write_table(rows, data, timeouts, nocache, ns, grids, saddle)
    written = [OUT / "table.md"]
    if VARIANTS:
        plot(data, timeouts, ns)
        written.append(OUT / "plot.png")
    if any(v[2] is not None for v in saddle) and len(grids) > 1:
        plot(data, timeouts, grids, saddle, "grid size g",
             "Saddle form, g × g grid, 5 s flight at tolerance 1e-6, one core", "saddle_plot.png",
             size_ticks=True)
        written.append(OUT / "saddle_plot.png")
    print("wrote " + " and ".join(map(str, written)))


if __name__ == "__main__":
    main()
