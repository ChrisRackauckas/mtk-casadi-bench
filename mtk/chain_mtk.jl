# MTK chain: the same system as vendor/symawe-casadi/scripts/kernel_mwe/chain.{py,jl}.
# A chain of N point masses hanging from an anchor at the origin, released level, flown for 5 s at
# abstol = reltol = 1e-6 from a first step of 1e-4 s.
#
#     julia --project=mtk mtk/chain_mtk.jl [masses] [rodas5p|fbdf][_fd][_block]
#
# By default MTK generates the analytic sparse Jacobian (jac = true) and the solver uses KLU.
# _fd: no generated Jacobian (jac = false); the solver computes it by sparse finite differences of
# the generated right-hand side, on MTK's sparsity pattern. Finite differences instead of
# ForwardDiff, because compiling MTK's generated code for dual numbers is what costs the time.
# _block: the block LU of common/block_lu.jl in place of KLU.

using ModelingToolkit, OrdinaryDiffEqRosenbrock, OrdinaryDiffEqBDF, LinearSolve, KLU
using ModelingToolkit: t_nounits as t, D_nounits as D
using ADTypes: AutoSparse, AutoFiniteDiff, KnownJacobianSparsityDetector
using SparseMatrixColorings: GreedyColoringAlgorithm
import FiniteDiff  # the backend of AutoFiniteDiff
include(joinpath(@__DIR__, "..", "common", "block_lu.jl"))

const REST, STIFFNESS, DAMPING, MASS = 1.0, 1e4, 50.0, 0.1
const GRAVITY = -9.81
const DURATION, REPEATS = 5.0, parse(Int, get(ENV, "REPEATS", "20"))
const TOLERANCE = parse(Float64, get(ENV, "TOL", "1e-6"))

"""The chain as a System: states x, y, z and vx, vy, vz of points 1..n; point 0 is the anchor."""
function chain_system(n)
    @variables x(t)[1:n] y(t)[1:n] z(t)[1:n] vx(t)[1:n] vy(t)[1:n] vz(t)[1:n]
    pos(k) = k == 0 ? (0.0, 0.0, 0.0) : (x[k], y[k], z[k])
    vel(k) = k == 0 ? (0.0, 0.0, 0.0) : (vx[k], vy[k], vz[k])
    # pull of link k (joining point k - 1 to point k) on point k - 1; point k gets minus it
    function pull(k)
        a, b, va, vb = pos(k - 1), pos(k), vel(k - 1), vel(k)
        delta = b .- a
        len = sqrt(sum(abs2, delta))
        unit = delta ./ len
        rate = sum((vb .- va) .* unit)
        tension = STIFFNESS * (len - REST) + DAMPING * rate
        return tension .* unit ./ MASS
    end
    pulls = [pull(k) for k in 1:n]
    eqs = Equation[]
    for k in 1:n
        # point k: pulled by link k (as point b: minus) and link k + 1 (as point a: plus)
        acc = (0.0, 0.0, GRAVITY) .- pulls[k] .+ (k < n ? pulls[k + 1] : (0.0, 0.0, 0.0))
        push!(eqs, D(x[k]) ~ vx[k], D(y[k]) ~ vy[k], D(z[k]) ~ vz[k])
        push!(eqs, D(vx[k]) ~ acc[1], D(vy[k]) ~ acc[2], D(vz[k]) ~ acc[3])
    end
    @named chain = System(eqs, t)
    return chain, (x, y, z, vx, vy, vz)
end

n = isempty(ARGS) ? 20 : parse(Int, ARGS[1])
solver_name = length(ARGS) > 1 ? ARGS[2] : "rodas5p"
method, options... = split(solver_name, "_")
method in ("rodas5p", "fbdf") && all(in(("fd", "block")), options) ||
    error("solver must be rodas5p or fbdf, optionally followed by _fd and/or _block")
finite_differences, block = "fd" in options, "block" in options

build_seconds = @elapsed begin
    sys, (x, y, z, vx, vy, vz) = chain_system(n)
    sys = mtkcompile(sys)
    u0 = [[x[k] => REST * k for k in 1:n]; [y[k] => 0.0 for k in 1:n]; [z[k] => 0.0 for k in 1:n];
          [vx[k] => 0.0 for k in 1:n]; [vy[k] => 0.0 for k in 1:n]; [vz[k] => 0.0 for k in 1:n]]
    prob = ODEProblem(sys, u0, (0.0, DURATION); jac = !finite_differences, sparse = true)
    # the nodes of the block LU: point k's position and velocity, where mtkcompile put them
    nodes = [ModelingToolkit.SymbolicIndexingInterface.variable_index(sys, v[k])
             for v in (x, y, z, vx, vy, vz), k in 1:n]
    linsolve = block ? BlockLU(nodes) : KLUFactorization()
    # with _fd: sparse finite differences on MTK's pattern (prob.f.jac_prototype, as sparse = true)
    autodiff = finite_differences ?
        AutoSparse(AutoFiniteDiff(); coloring_algorithm = GreedyColoringAlgorithm(),
                   sparsity_detector = KnownJacobianSparsityDetector(prob.f.jac_prototype)) :
        nothing
    algorithm = autodiff === nothing ?
        (method == "fbdf" ? FBDF(; linsolve) : Rodas5P(; linsolve)) :
        (method == "fbdf" ? FBDF(; linsolve, autodiff) : Rodas5P(; linsolve, autodiff))
end

# Workaround for https://github.com/SciML/LinearSolve.jl/issues/1596: LinearSolve's default
# NonstructuralZeros.Auto drops the stored zeros of W (about 44 % of them here) and redoes the KLU
# symbolic analysis each time one of them turns nonzero, which costs 20-40 % per step. OrdinaryDiffEq
# gives no way to pass the assumption, so it is switched off on the solver's linear cache after
# `init`. Set LINSOLVE_REDUCTION=auto to keep LinearSolve's default.
const REDUCTION_OFF = get(ENV, "LINSOLVE_REDUCTION", "off") == "off"

function fly()
    integrator = init(prob, algorithm; abstol = TOLERANCE, reltol = TOLERANCE, dt = 1e-4,
                      save_everystep = false)
    cache = integrator.cache
    reduction = (hasproperty(cache, :linsolve) ? cache.linsolve :
                 cache.nlsolver.cache.linsolve).sparse_reduction
    if REDUCTION_OFF && reduction !== nothing  # the block LU has no reduction
        reduction.pending = false
        reduction.active = false
    end
    return solve!(integrator)
end
first_seconds = @elapsed sol = fly()
# printed (and flushed) now, so that bin/bench.py can stop a run whose build and first solve take too long
println("build ", round(build_seconds; digits = 2), " s, first solve ", round(first_seconds; digits = 2), " s")
flush(stdout)
steps, rejected = sol.stats.naccept, sol.stats.nreject
tip = [sol[v][end][n] for v in (x, y, z)]
seconds = minimum(@elapsed(fly()) for _ in 1:REPEATS)

println("$n masses ($solver_name): $steps steps, $rejected rejected")
println("tip at t = 5 s: ", round.(tip; digits = 9))
println(round(1e6seconds / steps; digits = 1), " us per step")
