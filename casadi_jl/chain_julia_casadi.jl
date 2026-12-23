# CasADi chain from Julia, with CasADi's native Julia bindings (CasADiNative.jl) and no Python:
# the same system as vendor/symawe-casadi/scripts/kernel_mwe/chain.{py,jl} and mtk/chain_mtk.jl.
# A chain of N point masses hanging from an anchor at the origin, released level, flown for 5 s at
# abstol = reltol = 1e-6 from a first step of 1e-4 s.
#
# As in chain.py, one kernel (a link) is written once as a CasADi SX function and compiled with
# its Jacobian to C. CasADi maps the kernel over the links, so the generated C loops over one copy
# of it and its size does not grow with N. Two functions are generated: the right-hand side (the
# mapped kernel, wired into the state derivative by CasADi) and the kernel Jacobians of all links,
# which Julia adds into a sparse Jacobian through index arrays planned once. The system C compiler
# builds a shared library, loaded with dlopen and called through ccall. The integration is done by
# OrdinaryDiffEq (Rodas5P or FBDF) with KLU, as in mtk/chain_mtk.jl, or with the block LU of
# common/block_lu.jl (rodas5p_block, fbdf_block).
#
# CasADiNative.jl supports Julia 1.10 to 1.13 only (one binary per Julia minor), so:
#
#     julia +1.13 --project=casadi_jl -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 --project=casadi_jl casadi_jl/chain_julia_casadi.jl [masses] [rodas5p|fbdf|rodas5p_block|fbdf_block]

import CasADiNative as ca
using OrdinaryDiffEqRosenbrock, OrdinaryDiffEqBDF, LinearSolve, KLU, SparseArrays, Libdl
include(joinpath(@__DIR__, "..", "common", "block_lu.jl"))

const REST, STIFFNESS, DAMPING, MASS = 1.0, 1e4, 50.0, 0.1
const GRAVITY = -9.81
const DURATION, REPEATS = 5.0, parse(Int, get(ENV, "REPEATS", "20"))
const TOLERANCE = parse(Float64, get(ENV, "TOL", "1e-6"))

# The state is (x, y, z, vx, vy, vz), each a block of n entries for points 1..n. Point 0 is the
# anchor. Link k joins point k - 1 (its point a) to point k (its point b).

"""The kernel and its Jacobian: the pull of one link on its point a, as an acceleration (point b
gets minus it), from pos_a, pos_b, vel_a, vel_b; and its 3 × 12 Jacobian in those inputs."""
function link_kernel()
    pos_a, pos_b, vel_a, vel_b = (ca.SX.sym(name, 3) for name in ("pos_a", "pos_b", "vel_a", "vel_b"))
    delta = pos_b - pos_a
    len = ca.norm_2(delta)
    unit = delta / len
    tension = STIFFNESS * (len - REST) + DAMPING * ca.dot(vel_b - vel_a, unit)
    pull = (tension / MASS) * unit
    inputs = [pos_a, pos_b, vel_a, vel_b]
    return ca.Function("link", inputs, [pull]),
           ca.Function("link_jacobian", inputs, [ca.densify(ca.jacobian(pull, vcat(inputs...)))])
end

"""The inputs of every link as 3 × n MX matrices, column k for link k."""
function link_inputs(x, n)
    anchor = ca.MX.zeros(3, 1)
    pos = hcat(anchor, ca.reshape(x[1:3n], n, 3)')  # 3 × (n + 1), column k + 1 is point k
    vel = hcat(anchor, ca.reshape(x[3n+1:6n], n, 3)')
    return pos[:, 1:n], pos[:, 2:n+1], vel[:, 1:n], vel[:, 2:n+1]
end

"""The right-hand side as an MX vector of the MX state `x`, and the kernel Jacobians of all links
as a dense 3 × 12n MX matrix (column-major: link k's block is columns 12k - 11 to 12k)."""
function chain_functions(x, n)
    link, link_jacobian = link_kernel()
    inputs = link_inputs(x, n)
    pulls = ca.map(link, n)(inputs...)
    # point k: minus the pull of link k (as its point b), plus that of link k + 1 (as its point a)
    acc = hcat(pulls[:, 2:n], ca.MX.zeros(3, 1)) - pulls +
          ca.repmat(ca.MX([0.0, 0.0, GRAVITY]), 1, n)
    rhs = vcat(x[3n+1:6n], ca.vec(acc'))
    return rhs, ca.map(link_jacobian, n)(inputs...)
end

"""State index of component c (1 to 3) of point i's position (offset 0) or velocity (offset 3n);
0 for the anchor."""
index(i, c, offset, n) = i == 0 ? 0 : offset + (c - 1) * n + i

"""The Jacobian's sparse pattern (with its diagonal, so that the solvers' W = I/(γh) - J shares
it), the places of the kinematic block d(pos)/d(vel) = I in it, and for every entry of the kernel
Jacobians (in their column-major order) its place in the pattern and its sign (0: the anchor)."""
function jacobian_plan(n)
    # kernel input j (1 to 12) of link k: (pos_a, pos_b, vel_a, vel_b) of points (k - 1, k)
    column(k, j) = index(k - 2 + mod1(cld(j, 3), 2), mod1(j, 3), j > 6 ? 3n : 0, n)
    entries = [(index(k - 2 + side, i, 3n, n), column(k, j), side == 1 ? 1.0 : -1.0)
               for k in 1:n for j in 1:12 for i in 1:3 for side in 1:2]
    used = [e for e in entries if e[1] > 0 && e[2] > 0]
    pattern = sparse([1:6n; 1:3n; first.(used)], [1:6n; 3n+1:6n; getindex.(used, 2)], 0.0)
    slot(row, col) = pattern.colptr[col] - 1 +
                     searchsortedfirst(view(rowvals(pattern), nzrange(pattern, col)), row)
    places = [row > 0 && col > 0 ? slot(row, col) : 0 for (row, col, _) in entries]
    signs = [row > 0 && col > 0 ? sign : 0.0 for (row, col, sign) in entries]
    return pattern, slot.(1:3n, 3n+1:6n), reshape(places, 2, :), reshape(signs, 2, :)
end

"""A compiled CasADi function with one input and one output, called through its C entry point."""
struct Compiled
    entry::Ptr{Cvoid}
    arg::Vector{Ptr{Float64}}
    res::Vector{Ptr{Float64}}
    iw::Vector{Int}  # casadi_int is a 64-bit integer
    w::Vector{Float64}
end

"""Write `functions` to one C file, compile it and look up each function's entry point."""
function compile_functions(functions, directory)
    generator = ca.CodeGenerator("chain", Dict("with_header" => false))
    foreach(f -> ca.add(generator, f), functions)
    source = ca.generate(generator, directory * "/")
    library = joinpath(directory, "chain." * Libdl.dlext)
    # the flags of the PR's codegen.py, without -ffast-math
    run(`cc -O3 -march=native -fPIC -shared $source -o $library -lm`)
    handle = Libdl.dlopen(library)
    return map(functions) do f
        name = ca.name(f)
        sizes = [Ref{Int}(0) for _ in 1:4]  # arg, res, iw, w
        ccall(Libdl.dlsym(handle, name * "_work"), Cint,
              (Ref{Int}, Ref{Int}, Ref{Int}, Ref{Int}), sizes[1], sizes[2], sizes[3], sizes[4])
        Compiled(Libdl.dlsym(handle, name), fill(C_NULL, max(sizes[1][], 1)),
                 fill(C_NULL, max(sizes[2][], 1)), zeros(Int, sizes[3][]), zeros(sizes[4][]))
    end
end

"""out = f(x), with `out` the output's nonzeros in CasADi's (column-major) order."""
function call!(f::Compiled, out::AbstractVector{Float64}, x::AbstractVector{Float64})
    GC.@preserve x out begin
        f.arg[1] = pointer(x)
        f.res[1] = pointer(out)
        ccall(f.entry, Cint, (Ptr{Ptr{Float64}}, Ptr{Ptr{Float64}}, Ptr{Int}, Ptr{Float64}, Cint),
              f.arg, f.res, f.iw, f.w, 0)
    end
    return out
end

"""What the right-hand side and the Jacobian need, passed to them as the ODE's parameters."""
struct Chain
    rhs::Compiled
    link_jacobians::Compiled
    values::Vector{Float64}  # the kernel Jacobians of all links, 36n
    kinematic::Vector{Int}
    places::Matrix{Int}
    signs::Matrix{Float64}
end

rate!(du, u, chain, t) = (call!(chain.rhs, du, u); nothing)

function jacobian!(J, u, chain, t)
    call!(chain.link_jacobians, chain.values, u)
    values = nonzeros(J)
    fill!(values, 0.0)
    values[chain.kinematic] .= 1.0
    @inbounds for (e, value) in enumerate(chain.values), side in 1:2
        place = chain.places[side, e]
        place > 0 && (values[place] += chain.signs[side, e] * value)
    end
    return nothing
end

time_gradient!(dT, u, chain, t) = (fill!(dT, 0.0); nothing)  # the system is autonomous

n = isempty(ARGS) ? 20 : parse(Int, ARGS[1])
solver_name = length(ARGS) > 1 ? ARGS[2] : "rodas5p"
# rodas5p or fbdf with KLU; rodas5p_block or fbdf_block with the block LU above
method, linear = split(solver_name * "_klu", "_")[1:2]
# the nodes of the block LU: point j's position and velocity (see `index`)
nodes = [index(j, mod1(r, 3), r > 3 ? 3n : 0, n) for r in 1:6, j in 1:n]
linsolve = linear == "klu" ? KLUFactorization() : linear == "block" ? BlockLU(nodes) :
           error("unknown linear solver $linear")
algorithm = method == "fbdf" ? FBDF(; linsolve) : method == "rodas5p" ? Rodas5P(; linsolve) :
            error("solver must be rodas5p, fbdf, rodas5p_block or fbdf_block")

build_seconds = @elapsed begin
    x = ca.MX.sym("x", 6n)
    rhs, link_jacobians = chain_functions(x, n)
    rhs_c, link_jacobians_c = compile_functions(
        [ca.Function("rhs", [x], [rhs]), ca.Function("link_jacobians", [x], [link_jacobians])],
        mktempdir())
    pattern, kinematic, places, signs = jacobian_plan(n)
    chain = Chain(rhs_c, link_jacobians_c, zeros(36n), kinematic, places, signs)
    u0 = zeros(6n)
    u0[1:n] .= REST .* (1:n)
    prob = ODEProblem(ODEFunction(rate!; jac = jacobian!, tgrad = time_gradient!,
                                  jac_prototype = pattern), u0, (0.0, DURATION), chain)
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
tip = [sol.u[end][c * n] for c in 1:3]
if haskey(ENV, "STATE_FILE")  # the positions of all masses at t = 5 s, one line each (work precision)
    open(ENV["STATE_FILE"], "w") do io
        foreach(k -> println(io, join((sol.u[end][(c - 1) * n + k] for c in 1:3), " ")), 1:n)
    end
end
seconds = minimum(@elapsed(fly()) for _ in 1:REPEATS)

println("$n masses ($solver_name): $steps steps, $rejected rejected")
println("tip at t = 5 s: ", round.(tip; digits = 9))
println(round(1e6seconds / steps; digits = 1), " us per step")
