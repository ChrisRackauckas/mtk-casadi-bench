# The saddle form of saddle/mesh.jl with CasADi from Julia (CasADiNative.jl, no Python), as
# casadi_jl/chain_julia_casadi.jl does for the chain: one spring written once as a CasADi SX
# function and compiled with its Jacobian to C, mapped over the springs by CasADi, so that the
# generated C loops over one copy of it and its size does not grow with the mesh. Two functions
# are generated: the right-hand side and the spring Jacobians of all springs, which Julia adds into
# a sparse Jacobian through index arrays planned once. The integration is done by OrdinaryDiffEq
# (Rodas5P or FBDF) with KLU, on the whole matrix or (_schur) on its Schur complement
# (saddle/schur_klu.jl), as in saddle/saddle_kernel.jl.
#
# The state is that of saddle/saddle_kernel.jl: the positions of the free nodes, three each, then
# their velocities. The springs' inputs are gathered from it, and from the fixed nodes' positions,
# by indexing; each free node has at most four springs, so the forces are added up with four more
# gathers instead of a scatter.
#
# Each free node can have a mass of its own, and gravity can pull in -z (saddle/saddle_from_yaml.jl
# takes both from the YAML file); by default every node has the mass of `Saddle()` and there is no
# gravity, as in saddle/mesh.jl. The spring kernel gives forces; the right-hand side divides each
# node's sum by its mass, and the Jacobian scales each row by it. Each spring has a rest length,
# stiffness and damping of its own (the mesh's), passed to the kernel as three more inputs; when all
# springs have the same (SADDLE_REST=example, see saddle/mesh.jl), they are constants in it.
#
# CasADiNative.jl supports Julia 1.10 to 1.13 only (one binary per Julia minor), so it runs in the
# casadi_jl project:
#
#     julia +1.13 --project=casadi_jl -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 --project=casadi_jl saddle/saddle_casadi.jl [gridsize] [rodas5p|fbdf][_schur]

import CasADiNative as ca
using OrdinaryDiffEqRosenbrock, OrdinaryDiffEqBDF, LinearSolve, KLU, SparseArrays, Libdl
include(joinpath(@__DIR__, "mesh.jl"))
include(joinpath(@__DIR__, "schur_klu.jl"))
include(joinpath(@__DIR__, "jacobian_plan.jl"))

"""The kernel and its Jacobian: the pull of one spring on its first node, as a force (the second
node gets minus it), from pos_a, pos_b, vel_a, vel_b; and its 3 × 12 Jacobian in those inputs.
The stiffness [N/m], damping [Ns/m] and rest length [m] are the constants given, or with
`per_spring` three more (scalar) inputs.

With `drag`, a named tuple (rho0 [kg/m³], height_gnd [m], cd, diameter [m]), the segment's air drag
of SymbolicAWEModels.jl is added, without wind: the apparent wind is minus the mean velocity of
its ends, its part normal to the segment is the direction, and half of
0.5 rho cd |va| len diameter acts on each end, with rho = rho0 exp(-(max(z, 0) + height_gnd) / 8550)
at the height z of the middle of the segment. The kernel then gives the forces on both ends,
pull + half drag and -pull + half drag, and their 6 × 12 Jacobian."""
function spring_kernel(stiffness, damping, rest; per_spring = false, drag = nothing)
    pos_a, pos_b, vel_a, vel_b = (ca.SX.sym(name, 3) for name in ("pos_a", "pos_b", "vel_a", "vel_b"))
    if per_spring
        stiffness, damping, rest = ca.SX.sym("stiffness"), ca.SX.sym("damping"), ca.SX.sym("rest")
    end
    delta = pos_b - pos_a
    len = ca.norm_2(delta)
    unit = delta / len
    tension = stiffness * (len - rest) + damping * ca.dot(vel_b - vel_a, unit)
    pull = tension * unit
    if drag !== nothing
        height = ca.fmax((pos_a[3] + pos_b[3]) / 2, 0.0)
        rho = drag.rho0 * exp(-(height + drag.height_gnd) / 8550.0)
        apparent = -(vel_a + vel_b) / 2
        normal = apparent - ca.dot(apparent, unit) * unit
        speed = sqrt(ca.dot(apparent, apparent) + 1e-24)  # smooth_norm of SymbolicAWEModels.jl
        half_drag = 0.25 * rho * drag.cd * speed * len * drag.diameter * normal
        pull = vcat(pull + half_drag, -pull + half_drag)
    end
    states = [pos_a, pos_b, vel_a, vel_b]
    inputs = per_spring ? push!(copy(states), stiffness, damping, rest) : states
    return ca.Function("spring", inputs, [pull]),
           ca.Function("spring_jacobian", inputs, [ca.densify(ca.jacobian(pull, vcat(states...)))])
end

"""The right-hand side as an MX vector of the MX state `x`, and the spring Jacobians of all
springs as a dense 3 × 12s MX matrix (column-major: spring k's block is columns 12k - 11 to 12k).
`masses` are those of the free nodes [kg], `gravity` the acceleration of gravity [m/s², in -z];
the springs' stiffness, damping and rest length are those of the mesh; `drag` as in
`spring_kernel`, which makes the spring Jacobians 6 × 12s. `damping` is the
world-frame damping of each free node [Ns/m]."""
function saddle_functions(x, saddle, m::Mesh, masses, gravity; drag = nothing, damping = fill(saddle.drag, length(masses)))
    nfree, nsprings = count(>(0), m.free), length(m.springs)
    fixed = findall(==(0), m.free)
    # the columns of all nodes' positions: the free nodes' from the state, then the fixed ones'
    column = zeros(Int, length(m.start))
    column[m.free .> 0] .= m.free[m.free .> 0]
    column[fixed] .= nfree .+ (1:length(fixed))
    positions = hcat(ca.reshape(x[1:3nfree], 3, nfree),
                     ca.MX(ca.DM(reduce(hcat, m.start[fixed]))))
    velocities = hcat(ca.reshape(x[3nfree+1:6nfree], 3, nfree), ca.MX.zeros(3, 1))
    velocity_column = [m.free[i] > 0 ? m.free[i] : nfree + 1 for i in eachindex(m.start)]
    a, b = first.(m.springs), last.(m.springs)
    inputs = (positions[:, column[a]], positions[:, column[b]],
              velocities[:, velocity_column[a]], velocities[:, velocity_column[b]])
    # the same parameters for all springs (SADDLE_REST=example): constants in the kernel
    uniform = allequal(m.stiffness) && allequal(m.damping) && allequal(m.rest)
    spring, spring_jacobian = spring_kernel(first(m.stiffness), first(m.damping), first(m.rest);
                                            per_spring = !uniform, drag)
    if !uniform
        inputs = (inputs..., (ca.MX(ca.DM(collect(v)')) for v in (m.stiffness, m.damping, m.rest))...)
    end
    pulls = ca.map(spring, nsprings)(inputs...)
    # the pulls on each free node: +pull as a spring's first node, -pull as its second (with drag
    # the kernel's two forces), up to four, padded with a zero column
    signed = drag === nothing ? hcat(pulls, -pulls, ca.MX.zeros(3, 1)) :
             hcat(pulls[1:3, :], pulls[4:6, :], ca.MX.zeros(3, 1))
    incident = [Int[] for _ in 1:nfree]
    for (k, (i, j)) in enumerate(m.springs)
        m.free[i] > 0 && push!(incident[m.free[i]], k)
        m.free[j] > 0 && push!(incident[m.free[j]], nsprings + k)
    end
    degree = maximum(length, incident)
    force = -ca.times(velocities[:, 1:nfree], ca.MX(ca.DM(repeat(damping', 3))))
    for d in 1:degree
        force += signed[:, [d <= length(c) ? c[d] : 2nsprings + 1 for c in incident]]
    end
    acc = ca.times(force, ca.MX(ca.DM(repeat(1 ./ masses', 3))))
    if gravity != 0
        acc += ca.MX(ca.DM([zeros(2, nfree); fill(-gravity, 1, nfree)]))
    end
    rhs = vcat(x[3nfree+1:6nfree], ca.vec(acc))
    return rhs, ca.map(spring_jacobian, nsprings)(inputs...)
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
    generator = ca.CodeGenerator("saddle", Dict("with_header" => false))
    foreach(f -> ca.add(generator, f), functions)
    source = ca.generate(generator, directory * "/")
    library = joinpath(directory, "saddle." * Libdl.dlext)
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
struct Model
    rhs::Compiled
    spring_jacobians::Compiled
    values::Vector{Float64}  # the spring Jacobians of all springs, 36 per spring (72 with drag)
    kinematic::Vector{Int}
    diagonal::Vector{Int}
    drag::Vector{Float64}    # the world-frame damping over the mass, of each velocity row
    places::Matrix{Int}
    factors::Matrix{Float64} # sign over mass of each spring Jacobian entry, on both sides
end

rate!(du, u, model, t) = (call!(model.rhs, du, u); nothing)

function jacobian!(J, u, model, t)
    call!(model.spring_jacobians, model.values, u)
    values = nonzeros(J)
    fill!(values, 0.0)
    values[model.kinematic] .= 1.0
    values[model.diagonal] .= .-model.drag
    @inbounds for (e, value) in enumerate(model.values), side in 1:2
        place = model.places[side, e]
        place > 0 && (values[place] += model.factors[side, e] * value)
    end
    return nothing
end

time_gradient!(dT, u, model, t) = (fill!(dT, 0.0); nothing)  # the system is autonomous

"""Rodas5P or FBDF with KLU on the whole matrix, or with _schur on its Schur complement."""
function solver(solver_name)
    method, linear = split(solver_name * "_klu", "_")[1:2]
    linsolve = linear == "klu" ? KLUFactorization() : linear == "schur" ? SchurKLU() :
               error("unknown linear solver $linear")
    return method == "fbdf" ? FBDF(; linsolve) : method == "rodas5p" ? Rodas5P(; linsolve) :
           error("solver must be rodas5p, fbdf, rodas5p_schur or fbdf_schur")
end

"""The ODE problem of mesh `m`: the right-hand side and the spring Jacobians compiled to C, the
Jacobian's pattern planned once, and the free nodes at rest at their start positions. `masses`
are those of the free nodes [kg], in their order, `gravity` [m/s²] pulls in -z, and the flight
lasts `duration` [s]. The springs' rest lengths, stiffness and damping are those of the mesh.
`drag` adds the air drag of the springs (see `spring_kernel`). The world-frame damping of the
free nodes is saddle.drag [Ns/m], or with `damping_per_mass` saddle.drag [1/s] times each node's
mass, as in SymbolicAWEModels.jl. Shared with saddle/saddle_from_yaml.jl."""
function casadi_problem(saddle, m::Mesh; masses = fill(saddle.mass, count(>(0), m.free)),
                        gravity = 0.0, duration = DURATION, drag = nothing,
                        damping_per_mass = false)
    nfree = count(>(0), m.free)
    length(masses) == nfree || throw(ArgumentError("need one mass for each of the $nfree free nodes"))
    x = ca.MX.sym("x", 6nfree)
    damping = damping_per_mass ? saddle.drag .* masses : fill(saddle.drag, nfree)
    rhs, spring_jacobians = saddle_functions(x, saddle, m, masses, gravity; drag, damping)
    rhs_c, spring_jacobians_c = compile_functions(
        [ca.Function("rhs", [x], [rhs]), ca.Function("spring_jacobians", [x], [spring_jacobians])],
        mktempdir())
    pattern, kinematic, diagonal, damping, places, factors =
        jacobian_plan(m, saddle, masses; two_sided = drag !== nothing, damping)
    model = Model(rhs_c, spring_jacobians_c, zeros(size(places, 2)), kinematic, diagonal,
                  damping, places, factors)
    u0 = zeros(6nfree)
    for i in eachindex(m.start)
        m.free[i] > 0 && (u0[3m.free[i]-2:3m.free[i]] = m.start[i])
    end
    return ODEProblem(ODEFunction(rate!; jac = jacobian!, tgrad = time_gradient!,
                                  jac_prototype = pattern), u0, (0.0, duration), model)
end

"""Position of node i at the end of the flight `sol`."""
final_position(m::Mesh, sol, i) = m.free[i] == 0 ? m.start[i] :
    SVector{3}(sol.u[end][3m.free[i]-2:3m.free[i]])

"""Build the mesh with `make_mesh(saddle)` and the problem, fly it once to compile, then time it
and print the report. The build time includes making the mesh, as in saddle/saddle_kernel.jl.
`make_mesh` returns the mesh, or the mesh and the keyword arguments of `casadi_problem` (the
masses, gravity and duration). `saddle` gives the physical parameters, `fly_options` (abstol,
reltol, dt, maxiters) go to `fly`, and `rest_label` names the rest lengths in the report."""
function run_saddle(make_mesh, name, grid, solver_name; saddle = Saddle(), fly_options = (;),
                    rest_label = SADDLE_REST)
    algorithm = solver(solver_name)
    local m, prob
    build_seconds = @elapsed begin
        made = make_mesh(saddle)
        m, options = made isa Mesh ? (made, (;)) : made
        prob = casadi_problem(saddle, m; options...)
    end
    first_seconds = @elapsed sol = fly(prob, algorithm; fly_options...)
    report_compile(build_seconds, first_seconds)
    seconds = minimum(@elapsed(fly(prob, algorithm; fly_options...)) for _ in 1:REPEATS)
    report(m, "$(name)_$solver_name", grid, sol, seconds, i -> final_position(m, sol, i);
           rest_label)
    return sol
end

if abspath(PROGRAM_FILE) == @__FILE__
    g = isempty(ARGS) ? 4 : parse(Int, ARGS[1])
    solver_name = length(ARGS) > 1 ? ARGS[2] : "fbdf"
    run_saddle(saddle -> mesh(g, saddle), "casadi", g, solver_name)
end
