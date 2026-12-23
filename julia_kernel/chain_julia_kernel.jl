# The PR's Julia kernel (vendor/symawe-casadi/scripts/kernel_mwe/chain.jl) with OrdinaryDiffEq's
# solvers in place of its own Rodas5P: the same system as chain.{py,jl}, mtk/chain_mtk.jl and
# casadi_jl/chain_julia_casadi.jl. A chain of N point masses hanging from an anchor at the origin,
# released level, flown for 5 s at abstol = reltol = 1e-6 from a first step of 1e-4 s.
#
# The kernel (a link) is the one of chain.jl, written once as a plain function of a static vector,
# with its Jacobian from ForwardDiff, and the states are read without bounds checks as in the
# julia_kernel_block variant. The right-hand side and the Jacobian (the link Jacobians added into
# a sparse pattern planned once) are passed to OrdinaryDiffEq (Rodas5P or FBDF) with KLU, or with
# the block LU of common/block_lu.jl (rodas5p_block, fbdf_block).
#
#     julia --project=julia_kernel -e 'using Pkg; Pkg.instantiate()'
#     julia --project=julia_kernel julia_kernel/chain_julia_kernel.jl [masses] [rodas5p|fbdf|rodas5p_block|fbdf_block]

using ForwardDiff, LinearAlgebra, SparseArrays, StaticArrays
using OrdinaryDiffEqRosenbrock, OrdinaryDiffEqBDF, LinearSolve, KLU
include(joinpath(@__DIR__, "..", "common", "block_lu.jl"))

const DURATION, REPEATS = 5.0, parse(Int, get(ENV, "REPEATS", "20"))
const TOLERANCE = parse(Float64, get(ENV, "TOL", "1e-6"))

"""The chain: `n` links of rest length [m], stiffness [N/m] and damping [Ns/m] between point
masses [kg]."""
Base.@kwdef struct Chain
    n::Int = 20
    rest::Float64 = 1.0
    stiffness::Float64 = 1e4
    damping::Float64 = 50.0
    mass::Float64 = 0.1
    gravity::SVector{3, Float64} = SA[0.0, 0.0, -9.81]
end

"""The kernel: the pull of one link on its first point, from pos_a, pos_b, vel_a, vel_b."""
function link(inputs, chain)
    pos_a, pos_b, vel_a, vel_b = (inputs[SVector(3k + 1, 3k + 2, 3k + 3)] for k in 0:3)
    delta = pos_b - pos_a
    len = norm(delta)
    unit = delta / len
    extension_rate = dot(vel_b - vel_a, unit)
    tension = chain.stiffness * (len - chain.rest) + chain.damping * extension_rate
    return tension * unit
end

# Link k joins point k - 1 to point k; point 0 is the anchor. The state is the positions of points
# 1..n, three each, then their velocities.
"""State indices of point `i`'s three components after `offset`, zeros for the anchor."""
index(i, offset) = i == 0 ? SVector(0, 0, 0) : SVector(1, 2, 3) .+ (offset + 3i - 3)
Base.@propagate_inbounds point(x, i, offset) = i == 0 ? zero(SVector{3, Float64}) :
    (j = offset + 3i - 3; SVector(x[j + 1], x[j + 2], x[j + 3]))
Base.@propagate_inbounds inputs(x, k, n) =
    [point(x, k - 1, 0); point(x, k, 0); point(x, k - 1, 3n); point(x, k, 3n)]
columns(k, n) = [index(k - 1, 0); index(k, 0); index(k - 1, 3n); index(k, 3n)]
rows(k, n) = ((index(k - 1, 3n), 1), (index(k, 3n), -1))

"""What the right-hand side and the Jacobian need, passed to them as the ODE's parameters: the
chain, the place in the Jacobian's pattern of entry (i, j) of side 1 or 2 of link k (0 for the
anchor's), and the places of the identity block that makes positions move at the velocities."""
struct Model
    chain::Chain
    slots::Array{Int, 4}
    kinematic::Vector{Int}
end

function rate!(rate, x, model, t)
    chain = model.chain
    n = chain.n
    rate[1:3n] .= @view x[3n+1:6n]
    foreach(i -> rate[index(i, 3n)] = chain.gravity, 1:n)
    @inbounds for k in 1:n
        pull = link(inputs(x, k, n), chain) / chain.mass
        for (at, sign) in rows(k, n)
            at[1] > 0 && (rate[at] += sign * pull)
        end
    end
    return nothing
end

function jacobian!(J, x, model, t)
    chain, values = model.chain, nonzeros(J)
    fill!(values, 0)
    values[model.kinematic] .= 1
    for k in 1:chain.n
        jacobian = ForwardDiff.jacobian(link_inputs -> link(link_inputs, chain),
                                        @inbounds inputs(x, k, chain.n))
        for (side, block) in enumerate((jacobian, -jacobian) ./ chain.mass)
            @inbounds for j in 1:12, i in 1:3
                slot = model.slots[i, j, side, k]
                slot > 0 && (values[slot] += block[i, j])
            end
        end
    end
    return nothing
end

time_gradient!(dT, x, model, t) = (fill!(dT, 0.0); nothing)  # the system is autonomous

"""The model and the Jacobian's sparse pattern, with its diagonal, so that the solvers'
W = I/(γh) - J shares it; planned as in chain.jl's `Solver`."""
function plan(chain)
    n = chain.n
    entries = [(k, side, i, j, row, col) for k in 1:n
               for (side, (at, _)) in enumerate(rows(k, n)) for (i, row) in enumerate(at)
               for (j, col) in enumerate(columns(k, n)) if row > 0 && col > 0]
    pattern = sparse([1:6n; 1:3n; getindex.(entries, 5)],
                     [1:6n; 3n+1:6n; getindex.(entries, 6)], 0.0)
    slot(row, col) = pattern.colptr[col] - 1 + searchsortedfirst(
        view(rowvals(pattern), nzrange(pattern, col)), row)
    slots = zeros(Int, 3, 12, 2, n)
    for (k, side, i, j, row, col) in entries
        slots[i, j, side, k] = slot(row, col)
    end
    return Model(chain, slots, slot.(1:3n, 3n+1:6n)), pattern
end

n = isempty(ARGS) ? 20 : parse(Int, ARGS[1])
solver_name = length(ARGS) > 1 ? ARGS[2] : "fbdf_block"
# rodas5p or fbdf with KLU; rodas5p_block or fbdf_block with the block LU
method, linear = split(solver_name * "_klu", "_")[1:2]
# the nodes of the block LU: point j's position (3j-2:3j) and velocity (3n+3j-2:3n+3j)
nodes = [r <= 3 ? 3j - 3 + r : 3n + 3j - 6 + r for r in 1:6, j in 1:n]
linsolve = linear == "klu" ? KLUFactorization() : linear == "block" ? BlockLU(nodes) :
           error("unknown linear solver $linear")
algorithm = method == "fbdf" ? FBDF(; linsolve) : method == "rodas5p" ? Rodas5P(; linsolve) :
            error("solver must be rodas5p, fbdf, rodas5p_block or fbdf_block")

build_seconds = @elapsed begin
    chain = Chain(; n)
    model, pattern = plan(chain)
    u0 = zeros(6n)
    u0[1:3:3n] .= chain.rest .* (1:n)
    prob = ODEProblem(ODEFunction(rate!; jac = jacobian!, tgrad = time_gradient!,
                                  jac_prototype = pattern), u0, (0.0, DURATION), model)
end

# Workaround for https://github.com/SciML/LinearSolve.jl/issues/1596, as in
# casadi_jl/chain_julia_casadi.jl: LinearSolve's default NonstructuralZeros.Auto drops the stored
# zeros of W and redoes the KLU symbolic analysis each time one of them turns nonzero. It is
# switched off on the solver's linear cache after `init`. Set LINSOLVE_REDUCTION=auto to keep
# LinearSolve's default.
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
tip = sol.u[end][3n-2:3n]
if haskey(ENV, "STATE_FILE")  # the positions of all masses at t = 5 s, one line each (work precision)
    open(ENV["STATE_FILE"], "w") do io
        foreach(k -> println(io, join(sol.u[end][3k-2:3k], " ")), 1:n)
    end
end
seconds = minimum(@elapsed(fly()) for _ in 1:REPEATS)

println("$n masses ($solver_name): $steps steps, $rejected rejected")
println("tip at t = 5 s: ", round.(tip; digits = 9))
println(round(1e6seconds / steps; digits = 1), " us per step")
