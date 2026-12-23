#!/usr/bin/env python3
"""Benchmark driver: the same chain in several variants, interleaved, one subprocess per run.

    .venv/bin/python bin/bench.py            # N = 5 20 80 320 1280, 3 rounds
    N="5 20" ROUNDS=1 .venv/bin/python bin/bench.py

Default variants (those of the plot, and mtk_array): casadi (vendored chain.py), julia_kernel_block (vendored
chain.jl with the block LU in place of KLU), julia_kernel_fbdf_block (the Julia kernel with FBDF and
the block LU, julia_kernel/chain_julia_kernel.jl), casadi_jl_fbdf_block (CasADi from Julia, FBDF,
block LU), mtk_fbdf_fd_block (MTK, FBDF, no generated Jacobian, block LU, mtk/chain_mtk.jl) and
mtk_array (see below).

Others, when named in VARIANTS: julia_kernel (with KLU), mtk_rodas5p and mtk_fbdf (generated
Jacobian, KLU), mtk_rodas5p_block and mtk_fbdf_block (generated Jacobian, block LU), mtk_fbdf_fd
(sparse finite differences, KLU), julia_kernel_rodas5p, julia_kernel_fbdf and
julia_kernel_rodas5p_block, and casadi_jl_rodas5p, casadi_jl_fbdf (with KLU) and
casadi_jl_rodas5p_block
(casadi_jl/chain_julia_casadi.jl, CasADi's native Julia bindings, run on Julia 1.13), and the
saddle form, a 2D mesh instead of the chain: saddle_kernel_fbdf, saddle_kernel_rodas5p (the
hand-written kernel with KLU, saddle/saddle_kernel.jl), saddle_kernel_fbdf_schur and
saddle_kernel_rodas5p_schur (the same with KLU on the Schur complement, saddle/schur_klu.jl),
saddle_mtk_fbdf and saddle_mtk_rodas5p (MTK without a generated Jacobian, saddle/saddle_mtk.jl),
saddle_mtk_dnordsieck (the same MTK system as a DAE with DNordsieckBDF)
and saddle_casadi_fbdf, saddle_casadi_rodas5p, saddle_casadi_fbdf_schur and
saddle_casadi_rodas5p_schur (CasADi from Julia, saddle/saddle_casadi.jl, in the casadi_jl project
on Julia 1.13), and saddle_yaml_fbdf, saddle_yaml_rodas5p, saddle_yaml_fbdf_schur and
saddle_yaml_rodas5p_schur (the same, with the mesh read from saddle/data/saddle_gridsize<g>.yaml
by saddle/saddle_from_yaml.jl; only g = 3, 4 and 5 exist, other grid sizes are skipped), run for
the grid sizes in GRID instead of N; their n
column is the grid size, their tip columns the position of the probe node. Each
run is pinned to one core, one thread. Rows are appended to output/results/results.csv as they finish,
so an interrupted sweep keeps what it has.

Also: mtk_array (block LU, in the default set) and mtk_array_klu (optional)
(mtk/chain_mtk_array.jl): a hand-written Julia kernel inside an MTK wrapper, its sparse Jacobian
from ForwardDiff, solved as a DAE with DNordsieckBDF and the block LU or KLU. MTK generates neither the
equations' derivatives nor the Jacobian here, so these are not comparable with the other mtk_* variants.

Environment: N, GRID (grid sizes of the saddle variants, default "4 10 20 40"), ROUNDS, CORE
(default 2), COMPILE_TIMEOUT (seconds, default 30: a run is stopped if it has not finished its
build and first solve by then, counted from its start, so with Julia's start-up and package
loading), TIMEOUT (seconds, default 3600, for the whole run), TOL (default 1e-6, the absolute and relative
tolerance of every variant; casadi and julia_kernel[_block] get it through their timed copies), VARIANTS (default the six above, space
separated), JULIA_OBJCACHE (set it to 0 to turn Julia 1.14's on-disk cache of compiled code off;
by default it is on, cold in round 1 and warm after, as casadi's kernel cache), JULIA_CHANNEL
(juliaup channel of the Julia variants, default 1.14+opt) and CASADI_JL_CHANNEL (that of the
casadi_jl, saddle_casadi and saddle_yaml variants, default 1.13; CasADiNative.jl does not support 1.14 yet).
SADDLE_REST (rest lengths of the saddle's springs: prestretch, the default, 0.98 times their
length at the start; example, 0.01 m for all, as examples/saddle_form.jl; see saddle/mesh.jl)
is passed to the saddle variants.
"""

import csv
import functools
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MWE = ROOT / "vendor/symawe-casadi/scripts/kernel_mwe"
OUT = ROOT / "output/results"
FIELDS = ["round", "n", "variant", "cache", "status", "steps", "rejected", "us_per_step",
          "flight_s", "build_s", "first_s", "tip_x", "tip_y", "tip_z", "load1", "wall_s"]

NS = [int(v) for v in os.environ.get("N", "5 20 80 320 1280").split()]
GRID = [int(v) for v in os.environ.get("GRID", "4 10 20 40").split()]
ROUNDS = int(os.environ.get("ROUNDS", "3"))
CORE = os.environ.get("CORE", "2")
TIMEOUT = float(os.environ.get("TIMEOUT", "3600"))
COMPILE_TIMEOUT = float(os.environ.get("COMPILE_TIMEOUT", "30"))
VARIANTS = os.environ.get("VARIANTS", "casadi julia_kernel_block julia_kernel_fbdf_block "
                          "casadi_jl_fbdf_block mtk_fbdf_fd_block mtk_array").split()
JULIA = ("julia", "+" + os.environ.get("JULIA_CHANNEL", "1.14+opt"))
JULIA_CASADI = ("julia", "+" + os.environ.get("CASADI_JL_CHANNEL", "1.13"))


def replace_once(text, old, new):
    assert text.count(old) == 1, f"expected exactly one {old!r}"
    return text.replace(old, new)


def timed_copies():
    """Copies of the vendored scripts that also time the build and the first flight. The vendored
    files stay unchanged; the added lines only call the clock around existing statements and print
    the two times as soon as the first flight is done (see COMPILE_TIMEOUT)."""
    directory = OUT / "timed"
    directory.mkdir(parents=True, exist_ok=True)
    py = (MWE / "chain.py").read_text()
    # the tolerance from TOL and the number of timed flights from REPEATS (default 1e-6 and 20, as
    # in the vendored file), for the work-precision sweep
    py = replace_once(py, "DURATION, TOLERANCE, REPEATS = 5.0, 1e-6, 20",
                      'import os\nDURATION, TOLERANCE, REPEATS = 5.0, float(os.environ.get("TOL", "1e-6")), '
                      'int(os.environ.get("REPEATS", "20"))')
    py = replace_once(py, "simulator = Simulator(chain(N), DURATION, TOLERANCE, TOLERANCE)",
                      "_b = timeit.default_timer()\n"
                      "simulator = Simulator(chain(N), DURATION, TOLERANCE, TOLERANCE)\n"
                      "_b = timeit.default_timer() - _b")
    py = replace_once(py, "tip = fly()[3 * N - 3:3 * N]",
                      "_f = timeit.default_timer()\n"
                      "_state = fly()\n"
                      "tip = _state[3 * N - 3:3 * N]\n"
                      "_f = timeit.default_timer() - _f\n"
                      'print(f"build {_b:.3f} s, first solve {_f:.3f} s", flush=True)\n'
                      "if os.environ.get('STATE_FILE'):  # all positions at t = 5 s (work precision)\n"
                      "    np.savetxt(os.environ['STATE_FILE'], _state[:3 * N].reshape(N, 3), '%.17g')")
    jl = (MWE / "chain.jl").read_text()
    jl = replace_once(jl, "solver = Solver(chain, 1e-6, 1e-6)",
                      "build_seconds = time()\nTOLERANCE = parse(Float64, get(ENV, \"TOL\", \"1e-6\"))\n"
                      "solver = Solver(chain, TOLERANCE, TOLERANCE)\n"
                      "build_seconds = time() - build_seconds")
    jl = replace_once(jl, "tip = fly(solver, x, 5.0)[3chain.n-2:3chain.n]",
                      "first_seconds = time()\n"
                      "tip = fly(solver, x, 5.0)[3chain.n-2:3chain.n]\n"
                      "first_seconds = time() - first_seconds\n"
                      'println("build $(round(build_seconds; digits = 3)) s, '
                      'first solve $(round(first_seconds; digits = 3)) s")\n'
                      "flush(stdout)")
    (directory / "chain.py").write_text(py)
    (directory / "chain.jl").write_text(jl)
    (directory / "chain_block.jl").write_text(block_lu_kernel(jl))
    return directory


def block_lu_kernel(jl):
    """The timed Julia kernel with the block LU of common/block_factors.jl in place of KLU: the
    same Rodas5P, with the factorization and the 8 solves of each step swapped, and the right-hand
    side without bounds checks when it reads the states."""
    jl = replace_once(jl, "using ForwardDiff, KLU, LinearAlgebra, SparseArrays, StaticArrays\n",
                      "using ForwardDiff, KLU, LinearAlgebra, SparseArrays, StaticArrays\n"
                      f"include(\"{ROOT / 'common/block_factors.jl'}\")\n")
    jl = replace_once(jl, "factors::KLU.KLUFactorization{Float64, Int}", "factors::BlockFactors")
    start = jl.index("    factors = KLU.KLUFactorization(system)")
    end = jl.index("    KLU.klu_factor!(factors)\n") + len("    KLU.klu_factor!(factors)\n")
    # node j: point j's position (3j-2:3j) and velocity (3n+3j-2:3n+3j), as in `index`
    jl = jl[:start] + ("    factors = BlockFactors(system, [r <= 3 ? 3j - 3 + r : 3n + 3j - 6 + r "
                       "for r in 1:6, j in 1:n])\n") + jl[end:]
    jl = replace_once(jl, "klu!(solver.factors, solver.system)",
                      "factor!(solver.factors, solver.system)")
    # in place: the forward sweep reads all of b before the backward sweep writes x
    jl = replace_once(jl, "ldiv!(solver.factors, solver.stages[k])",
                      "solve_factored!(solver.stages[k], solver.factors, solver.stages[k])")
    # read each point's three states one by one, without bounds checks: indexing with an SVector of
    # indices keeps its checks under @inbounds, and they cost 2/3 of the right-hand side
    jl = replace_once(jl, "point(x, i, offset) = i == 0 ? zero(SVector{3, Float64}) : x[index(i, offset)]",
                      "Base.@propagate_inbounds point(x, i, offset) = i == 0 ? zero(SVector{3, Float64}) :\n"
                      "    (j = offset + 3i - 3; SVector(x[j + 1], x[j + 2], x[j + 3]))")
    jl = replace_once(jl, "inputs(x, k, n) = [", "Base.@propagate_inbounds inputs(x, k, n) = [")
    jl = replace_once(jl, "    for k in 1:n\n        pull = link(", "    @inbounds for k in 1:n\n        pull = link(")
    return jl


# the Julia kernel with OrdinaryDiffEq's solvers, in place of its own Rodas5P
JULIA_KERNEL_ODE = ("julia_kernel_rodas5p", "julia_kernel_fbdf", "julia_kernel_rodas5p_block",
                    "julia_kernel_fbdf_block")


# the saddle form (saddle/): a 2D mesh, run for the grid sizes in GRID instead of N
SADDLE = ("saddle_kernel_fbdf", "saddle_kernel_rodas5p", "saddle_kernel_fbdf_schur",
          "saddle_kernel_rodas5p_schur", "saddle_mtk_fbdf", "saddle_mtk_rodas5p",
          "saddle_mtk_dnordsieck", "saddle_casadi_fbdf", "saddle_casadi_rodas5p", "saddle_casadi_fbdf_schur",
          "saddle_casadi_rodas5p_schur", "saddle_yaml_fbdf", "saddle_yaml_rodas5p",
          "saddle_yaml_fbdf_schur", "saddle_yaml_rodas5p_schur")


def saddle_yaml(g):
    """The YAML file of the saddle_yaml variants for grid size g (only g = 3, 4 and 5 exist)."""
    return ROOT / f"saddle/data/saddle_gridsize{g}.yaml"


def julia_of(variant):
    """The julia command of a variant, None for casadi."""
    if variant == "casadi":
        return None
    return (JULIA_CASADI if variant.startswith(("casadi_jl_", "saddle_casadi_", "saddle_yaml_"))
            else JULIA)


@functools.cache
def has_objcache(julia):
    """Whether this Julia caches JIT-compiled code on disk (1.14 and later)."""
    if julia is None:
        return False
    done = subprocess.run(list(julia) + ["--startup-file=no", "-e", 'print(VERSION >= v"1.14-")'],
                          capture_output=True, text=True)
    return done.stdout.strip() == "true"


def command(variant, n, timed):
    pin = ["taskset", "-c", CORE]
    if variant == "casadi":
        return pin + [str(ROOT / ".venv/bin/python"), str(timed / "chain.py"), str(n)]
    if variant in ("julia_kernel", "julia_kernel_block"):
        script = "chain_block.jl" if variant == "julia_kernel_block" else "chain.jl"
        return pin + list(JULIA) + [f"--project={MWE}", str(timed / script), str(n)]
    if variant in JULIA_KERNEL_ODE:
        solver = variant.removeprefix("julia_kernel_")
        return pin + list(JULIA) + [f"--project={ROOT / 'julia_kernel'}",
                      str(ROOT / "julia_kernel/chain_julia_kernel.jl"), str(n), solver]
    if variant.startswith("saddle_yaml_"):
        solver = variant.removeprefix("saddle_yaml_")
        return pin + list(JULIA_CASADI) + [f"--project={ROOT / 'casadi_jl'}",
                      str(ROOT / "saddle/saddle_from_yaml.jl"), str(saddle_yaml(n)), solver, "bench"]
    if variant in SADDLE:
        model, solver = variant.removeprefix("saddle_").split("_", 1)
        project = ROOT / ("casadi_jl" if model == "casadi" else "saddle")
        return pin + list(julia_of(variant)) + [f"--project={project}",
                      str(ROOT / f"saddle/saddle_{model}.jl"), str(n), solver]
    if variant.startswith("casadi_jl_"):
        solver = variant.removeprefix("casadi_jl_")
        return pin + list(JULIA_CASADI) + [f"--project={ROOT / 'casadi_jl'}",
                      str(ROOT / "casadi_jl/chain_julia_casadi.jl"), str(n), solver]
    if variant in ("mtk_array", "mtk_array_klu"):
        backend = "block" if variant == "mtk_array" else "klu"
        return pin + list(JULIA) + [f"--project={ROOT / 'mtk'}",
                      str(ROOT / "mtk/chain_mtk_array.jl"), str(n), backend]
    solver = variant.removeprefix("mtk_")
    return pin + list(JULIA) + [f"--project={ROOT / 'mtk'}", str(ROOT / "mtk/chain_mtk.jl"), str(n),
                  solver]


def parse(output):
    row = {}
    if m := re.search(r"(\d+) masses.*?: (\d+) steps, (\d+) rejected", output):
        row["steps"], row["rejected"] = int(m[2]), int(m[3])
    if m := re.search(r"grid (\d+):.*?: (\d+) steps, (\d+) rejected", output):  # the saddle
        row["steps"], row["rejected"] = int(m[2]), int(m[3])
    if m := re.search(r"(?:tip|node \d+) at t = 5 s: \[([^\]]*)\]", output):
        x, y, z = (float(v) for v in re.split(r"[,\s]+", m[1].strip()))
        row.update(tip_x=x, tip_y=y, tip_z=z)
    if m := re.search(r"([\d.]+) us per step", output):
        row["us_per_step"] = float(m[1])
    if m := re.search(r"build ([\d.]+) s, first solve ([\d.]+) s", output):
        row["build_s"], row["first_s"] = float(m[1]), float(m[2])
    if "steps" in row and "us_per_step" in row:
        row["flight_s"] = round(row["steps"] * row["us_per_step"] * 1e-6, 6)
    return row


def skipped(stopped, variant, n):
    """Whether variant hit a cap at this n or a smaller one, in any round so far."""
    return variant in stopped and n >= stopped[variant][0]


def run(variant, n, rnd, timed, stopped):
    # casadi caches its compiled kernels on disk, and Julia 1.14 the machine code its JIT compiles
    # (objcache). Both get the same treatment: every round-1 run gets an empty cache of its own, the
    # later rounds share one per variant that fills on first use, and a run is labelled by whether
    # it found it empty. Julia 1.13 has no such cache, so its runs are "n/a". JULIA_OBJCACHE=0 in
    # the environment turns Julia's cache off. The empty caches of round 1 (cold_*) are removed
    # after their run.
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", JULIA_NUM_THREADS="1")
    cache, cold = "n/a", None
    if variant == "casadi":
        if rnd == 1:
            cold = tempfile.mkdtemp(prefix="cold_", dir=OUT)
            env["XDG_CACHE_HOME"] = cold
        else:
            warm = OUT / "cache" / "warm"
            env["XDG_CACHE_HOME"] = str(warm)
        home = Path(env["XDG_CACHE_HOME"])
        cache = "warm" if any(home.rglob("*.so")) else "cold"
    elif env.get("JULIA_OBJCACHE") != "0" and has_objcache(julia_of(variant)):
        if rnd == 1:
            objcache = cold = Path(tempfile.mkdtemp(prefix="cold_julia_", dir=OUT))
        else:
            objcache = OUT / "cache" / "julia" / variant
            objcache.mkdir(parents=True, exist_ok=True)
        env["JULIA_OBJCACHE_PATH"] = str(objcache)
        cache = "warm" if any(f.is_file() for f in objcache.rglob("*")) else "cold"
    env["TOL"] = os.environ.get("TOL", "1e-6")
    row = dict.fromkeys(FIELDS, "")
    row.update(round=rnd, n=n, variant=variant, cache=cache, load1=os.getloadavg()[0])
    if variant.startswith("saddle_yaml_") and not saddle_yaml(n).exists():
        row["status"] = f"skipped (no {saddle_yaml(n).name})"
        if cold:
            shutil.rmtree(cold, ignore_errors=True)
        return row
    if skipped(stopped, variant, n):
        row["status"] = f"skipped (>{stopped[variant][1]} at N={stopped[variant][0]})"
        if cold:
            shutil.rmtree(cold, ignore_errors=True)
        return row
    try:
        status, wall, stdout, stderr, returncode = watch(command(variant, n, timed), env, TIMEOUT)
        row["wall_s"] = wall
        if status == "timeout":
            row["status"] = "timeout"
            stopped[variant] = (n, f"{wall:.0f} s")  # it ran, so n is below any earlier cap
        else:
            row.update(parse(stdout))
            row["status"] = "ok" if returncode == 0 and row.get("steps") else "failed"
            if row["status"] == "failed":
                print(stderr[-2000:], file=sys.stderr)
    finally:
        if cold:
            shutil.rmtree(cold, ignore_errors=True)
    return row


def watch(cmd, env, limit):
    """Run cmd; stop it if it has not printed its build and first solve times within
    COMPILE_TIMEOUT seconds of its start, or not finished within `limit`. Returns the status
    ("done" or "timeout"), the wall time (the cap that was hit, for a timeout), the output and the
    return code."""
    start = time.time()
    process = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True)
    out, err, compiled = [], [], threading.Event()

    def read_out():
        for line in process.stdout:
            out.append(line)
            if "first solve" in line:
                compiled.set()

    def read_err():
        err.append(process.stderr.read())

    readers = [threading.Thread(target=read_out), threading.Thread(target=read_err)]
    for reader in readers:
        reader.start()
    status, wall = "done", None
    # wait for the build and first solve, or the process's end (a failure before them)
    while not compiled.wait(0.2):
        if process.poll() is not None:
            break
        if time.time() - start > COMPILE_TIMEOUT:
            status, wall = "timeout", COMPILE_TIMEOUT
            break
    if status == "done":
        try:
            process.wait(timeout=max(limit - (time.time() - start), 0))
        except subprocess.TimeoutExpired:
            status, wall = "timeout", limit
    if status == "timeout":
        process.kill()
        process.wait()
    for reader in readers:
        reader.join()
    if wall is None:
        wall = round(time.time() - start, 2)
    return status, wall, "".join(out), "".join(err), process.returncode


def remove_cold_caches():
    """Remove the empty round-1 caches (cold_*) that a run left behind, for example when it was
    interrupted, and those of older sweeps."""
    for path in OUT.glob("cold_*"):
        shutil.rmtree(path, ignore_errors=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    timed = timed_copies()
    path = OUT / "results.csv"
    new = not path.exists()
    stopped = {}
    try:
        sweep(path, new, timed, stopped)
    finally:
        remove_cold_caches()


def sweep(path, new, timed, stopped):
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        if new:
            writer.writeheader()
        # the chain variants for each N, then the saddle variants for each grid size
        chain = [v for v in VARIANTS if v not in SADDLE]
        saddle = [v for v in VARIANTS if v in SADDLE]
        runs = [("N", n, chain) for n in NS] + [("g", g, saddle) for g in GRID]
        total = ROUNDS * sum(len(variants) for _, _, variants in runs)
        count, start = 0, time.time()
        for rnd in range(1, ROUNDS + 1):
            for size, n, variants in runs:
                for variant in variants:
                    count += 1

                    def prefix():
                        elapsed = int(time.time() - start)
                        clock = f"{elapsed // 3600}:{elapsed // 60 % 60:02}:{elapsed % 60:02}"
                        return f"[{count}/{total} {clock}] round {rnd} {size}={n:<5} {variant:<23}"

                    if not skipped(stopped, variant, n):
                        print(f"{prefix()} running ...", flush=True)
                    row = run(variant, n, rnd, timed, stopped)
                    writer.writerow(row)
                    handle.flush()
                    print(f"{prefix()} {row['status']:<8} "
                          f"{row['us_per_step']!s:>7} us/step  build {row['build_s']!s:>7} s  "
                          f"first {row['first_s']!s:>7} s  load {row['load1']:.1f}", flush=True)


if __name__ == "__main__":
    main()
