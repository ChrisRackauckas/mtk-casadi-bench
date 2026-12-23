#!/usr/bin/env python3
"""Work-precision of the chain: flight time against the error of the positions at t = 5 s.

    .venv/bin/python scripts/work_precision.py run    # the sweep, into output/work-precision/results.csv
    .venv/bin/python scripts/work_precision.py plot   # work_precision.png and work_precision.md from it

`run` flies each variant once for every tolerance in TOLS (absolute = relative tolerance; default
1e-2 to 1e-9 in steps of about half a decade) and every N in N (default 20 80 320 1280 2560), with
bin/bench.py's commands, pinning and caches (the shared, warm
ones of its later rounds), and appends the rows to output/work-precision/results.csv. The reference
is Rodas5P from OrdinaryDiffEq with the Julia kernel and the block LU (julia_kernel_rodas5p_block)
at tolerance 1e-12, flown once. Each other run reports the fastest of REPEATS flights (default 3, against
20 in bin/bench.py) after the first. Settings: N, TOLS, REPEATS, VARIANTS (default casadi,
julia_kernel_fbdf_block, casadi_jl_fbdf_block and mtk_array), CORE and
COMPILE_TIMEOUT (default 900 s here), as for bin/bench.py. The sweep in docs/work-precision/
added 3e-10 and 1e-10 at N = 80 (N=80 TOLS="3e-10 1e-10"), for the FBDF variants to reach an
error of 1e-6 there.

Each run writes the positions of all masses at t = 5 s to output/work-precision/states/ (the
scripts do so when STATE_FILE is set). `plot` takes the error of a run as the largest difference
of any position coordinate of any mass from the reference's, and plots the flight time (steps ×
time per step) against it, one panel per N, for errors from 1e-2 to 1e-6 m. Not the tip alone:
a wave along the chain travels about 1580 masses in 5 s (1 m × sqrt(k/m) = 316 m/s), so from
N = 320 on the tip is still in free fall at t = 5 s, which every solver gets nearly exact.

The points of a variant are joined in the order of their
tolerance. work_precision.md gives the flight time at the errors 1e-2, 1e-3, ... 1e-6, interpolated
log-log between the two runs whose errors enclose it (the first such pair, going from the loosest
tolerance to the tightest); errors.csv the error and flight time of every run.
"""

import csv
import importlib.util
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output/work-precision"
REFERENCE, REFERENCE_TOL = "julia_kernel_rodas5p_block", 1e-12
ERRORS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
# four of the main plot's six: julia_kernel_block takes the same steps as casadi (the same Rodas5P),
# and mtk_fbdf_fd_block the same as julia_kernel_fbdf_block (the same FBDF)
VARIANTS = os.environ.get("VARIANTS", "casadi julia_kernel_fbdf_block casadi_jl_fbdf_block "
                          "mtk_array").split()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run():
    os.environ.setdefault("COMPILE_TIMEOUT", "900")  # MTK compiles for 212 s at N = 2560
    bench = load_module("bench", ROOT / "bin/bench.py")
    bench.OUT = OUT  # its timed copies and caches go here, not into output/results
    OUT.mkdir(parents=True, exist_ok=True)
    timed = bench.timed_copies()
    (OUT / "states").mkdir(exist_ok=True)
    ns = [int(v) for v in os.environ.get("N", "20 80 320 1280 2560").split()]
    tols = os.environ.get("TOLS", "1e-2 3e-3 1e-3 3e-4 1e-4 3e-5 1e-5 3e-6 1e-6 3e-7 1e-7 3e-8 "
                                  "1e-8 3e-9 1e-9").split()
    repeats = os.environ.get("REPEATS", "3")  # timed flights per run, the fastest counts
    runs = [(n, REFERENCE, f"{REFERENCE_TOL:g}") for n in ns]
    runs += [(n, variant, tol) for n in ns for variant in VARIANTS for tol in tols]
    path = OUT / "results.csv"
    new = not path.exists()
    if not new:  # an interrupted sweep goes on where it stopped
        with path.open() as handle:
            done = {(int(r["n"]), r["variant"], r["tol"]) for r in csv.DictReader(handle)
                    if r["status"] == "ok"}
        runs = [r for r in runs if r not in done]
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, ["tol", "repeats"] + bench.FIELDS)
        if new:
            writer.writeheader()
        try:
            for count, (n, variant, tol) in enumerate(runs, 1):
                os.environ["TOL"] = tol
                os.environ["STATE_FILE"] = str(state_file(n, variant, tol))
                # the reference's time is not used: one flight, not the minimum of 20
                os.environ["REPEATS"] = "1" if variant == REFERENCE and tol == f"{REFERENCE_TOL:g}" else repeats
                row = bench.run(variant, n, 2, timed, {})
                row["tol"], row["repeats"] = tol, os.environ["REPEATS"]
                writer.writerow(row)
                handle.flush()
                print(f"[{count}/{len(runs)}] N={n:<4} {variant:<26} tol {tol:<6} {row['status']:<8} "
                      f"{row['steps']!s:>6} steps  {row['flight_s']!s:>9} s", flush=True)
        finally:
            bench.remove_cold_caches()


def state_file(n, variant, tol):
    return OUT / "states" / f"{n}_{variant}_{tol}.txt"


def positions(n, variant, tol):
    with state_file(n, variant, tol).open() as handle:
        return [float(v) for line in handle for v in line.split()]


def load():
    """{n: {variant: [(tol, error, flight_s)]}}, the tolerances from loose to tight, the last run
    of each (n, variant, tol) counting."""
    rows = {}
    with (OUT / "results.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["status"] == "ok":
                rows[(int(row["n"]), row["variant"], float(row["tol"]))] = row
    reference = {n: positions(n, variant, row["tol"]) for (n, variant, tol), row in rows.items()
                 if variant == REFERENCE and tol == REFERENCE_TOL}
    data = {}
    for (n, variant, tol), row in sorted(rows.items(), key=lambda item: -item[0][2]):
        if (variant, tol) == (REFERENCE, REFERENCE_TOL) or n not in reference:
            continue
        error = max(abs(a - b) for a, b in zip(positions(n, variant, row["tol"]), reference[n]))
        data.setdefault(n, {}).setdefault(variant, []).append((tol, error, float(row["flight_s"])))
    return data


def at(points, target):
    """Flight time at the error `target`, log-log between the first two neighbouring runs (from
    loose to tight) whose errors enclose it; None if none do."""
    for (_, e1, t1), (_, e2, t2) in zip(points, points[1:]):
        if min(e1, e2) <= target <= max(e1, e2) and e1 > 0 and e2 > 0 and e1 != e2:
            share = (math.log(target) - math.log(e1)) / (math.log(e2) - math.log(e1))
            return math.exp(math.log(t1) + share * (math.log(t2) - math.log(t1)))
    return None


def plot():
    sys.argv[1:] = []  # table.py reads its CSV path from argv; only its styles are used here
    table = load_module("table", ROOT / "scripts/table.py")
    import matplotlib.pyplot as plt
    data = load()
    ns = sorted(data)
    with (OUT / "errors.csv").open("w", newline="") as handle:  # what the plot shows, without the states
        writer = csv.writer(handle)
        writer.writerow(["n", "variant", "tol", "error_m", "flight_s"])
        for n in ns:
            for variant, points in data[n].items():
                writer.writerows([n, variant, f"{tol:g}", f"{e:.3e}", t] for tol, e, t in points)
    variants = [v for v in table.ALL_VARIANTS if v[0] in VARIANTS]
    columns = min(3, len(ns) + 1)  # one cell more than the panels, for the legend
    rows = -(-(len(ns) + 1) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(5.2 * columns, 4.4 * rows),
                                facecolor="white", squeeze=False)
    cells = list(axes.flat)
    for axis, n in zip(cells, ns):
        table.style(axis, f"N = {n} masses, {6 * n:,} states", "seconds per 5 s flight",
                    "largest position error at t = 5 s [m]")
        for variant, label, color, marker in variants:
            points = [(e, t) for _, e, t in data[n].get(variant, []) if e > 0]
            if points:
                x, y = zip(*points)
                axis.plot(x, y, color=color, marker=marker, markersize=6, linewidth=1.8,
                          markeredgecolor="white", markeredgewidth=1.2, label=label)
        axis.set_xlim(2e-2, 5e-7)  # more accurate to the right
        shown = [t for _, e, t in (p for v in data[n].values() for p in v) if 5e-7 <= e <= 2e-2]
        if shown:
            axis.set_ylim(min(shown) / 1.3, max(shown) * 1.3)
    handles, labels = cells[0].get_legend_handles_labels()
    for axis in cells[len(ns):]:
        axis.axis("off")
    cells[len(ns)].legend(handles, labels, frameon=False, fontsize=9, loc="center",
                          labelcolor=table.TEXT)
    figure.suptitle("Work-precision of the chain: flight time against the largest position error of any mass (tolerances "
                    "1e-2 to 1e-9, at N = 80 to 1e-10), one core", x=0.01, ha="left", fontsize=12, color=table.TEXT)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(OUT / "work_precision.png", dpi=150)

    names = {v[0]: v[1] for v in table.ALL_VARIANTS}
    lines = []
    for n in ns:
        lines += [f"**N = {n}**, flight time [s] at a largest position error of\n",
                  "| variant | error at tol 1e-6 [m] | " + " | ".join(f"{e:.0e}" for e in ERRORS) + " |",
                  "|---|---:|" + "---:|" * len(ERRORS)]
        for variant, label, *_ in variants:
            points = data[n].get(variant)
            if not points:
                continue
            at_1e6 = next((e for tol, e, _ in points if tol == 1e-6), None)
            cells = [at(points, e) for e in ERRORS]
            lines.append(f"| {names[variant]} | {at_1e6:.1e} | "
                         + " | ".join("–" if c is None else f"{c:.3g}" for c in cells) + " |")
        lines.append("")
    (OUT / "work_precision.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    {"run": run, "plot": plot}[sys.argv[1] if len(sys.argv) > 1 else "plot"]()
