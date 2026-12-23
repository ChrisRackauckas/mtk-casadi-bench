# The saddle form read from the files of SymbolicAWEModels.jl, as saddle/saddle_from_yaml.jl does,
# but flown with the array version of MTK (as mtk/chain_mtk_array.jl does for the chain) instead
# of CasADi: the same model, settings, options and solvers.
#
# MTK gets two array equations, D(position) ~ velocity and D(velocity) ~ kernel(position,
# velocity), with position and velocity 3 × nfree matrices of the free nodes. `kernel` is a
# callable struct, registered with @register_array_symbolic, that holds the mesh and walks its
# springs once; MTK does not see inside it. The spring law, the spring's air drag, the masses of
# the nodes and of the springs, the world-frame damping and gravity are those of `spring_kernel`
# and `casadi_problem` in saddle/saddle_casadi.jl. MTK generates no Jacobian: the Jacobian of each
# spring comes from ForwardDiff and is added into the sparse pattern of saddle/jacobian_plan.jl,
# as saddle/saddle_kernel.jl does. Rodas5P or FBDF from OrdinaryDiffEq with KLU, on the whole
# matrix or (_schur) on its Schur complement (saddle/schur_klu.jl).
#
# The state is that of saddle/saddle_casadi.jl, the positions of the free nodes, three each, then
# their velocities: MTK's unknowns, position[1:3, 1:nfree] and velocity[1:3, 1:nfree] in
# column-major order (checked when the problem is built).
#
#     julia --project=saddle -e 'using Pkg; Pkg.instantiate()'
#     julia --project=saddle saddle/saddle_from_yaml_mtk.jl [file.yaml] [rodas5p|fbdf][_schur] [bench]

using ModelingToolkit, ForwardDiff, LinearAlgebra, SparseArrays, StaticArrays
using OrdinaryDiffEqRosenbrock, OrdinaryDiffEqBDF, LinearSolve, KLU
using ModelingToolkit: t_nounits as t, D_nounits as D
using ModelingToolkit.Symbolics: @register_array_symbolic
using ModelingToolkit.Symbolics.SymbolicUtils: Unknown
using ModelingToolkit.SymbolicIndexingInterface: variable_index
include(joinpath(@__DIR__, "mesh.jl"))
include(joinpath(@__DIR__, "schur_klu.jl"))
include(joinpath(@__DIR__, "jacobian_plan.jl"))
include(joinpath(@__DIR__, "read_yaml.jl"))

"""The right-hand side of the velocities, as a callable struct: the mesh, the inverse masses
[1/kg] and world-frame damping [Ns/m] of the free nodes, gravity [m/s², in -z] and the air drag
of the springs (`nothing`, or (rho0, height_gnd, cd, diameter))."""
struct SaddleKernel{Drag}
    mesh::Mesh
    inv_mass::Vector{Float64}
    damping::Vector{Float64}
    gravity::Float64
    drag::Drag
end

"""The forces of spring s on its two ends, from its inputs pos_a, pos_b, vel_a, vel_b (twelve):
pull and -pull, and with drag each plus half the drag; as `spring_kernel` of
saddle/saddle_casadi.jl, as an SVector of six."""
Base.@propagate_inbounds function spring_forces(k::SaddleKernel, s, inputs)
    m = k.mesh
    pos_a, pos_b, vel_a, vel_b = (inputs[SVector(3j + 1, 3j + 2, 3j + 3)] for j in 0:3)
    delta = pos_b - pos_a
    len = norm(delta)
    unit = delta / len
    tension = m.stiffness[s] * (len - m.rest[s]) + m.damping[s] * dot(vel_b - vel_a, unit)
    pull = tension * unit
    k.drag === nothing && return [pull; -pull]
    drag = k.drag
    height = max((pos_a[3] + pos_b[3]) / 2, 0.0)
    rho = drag.rho0 * exp(-(height + drag.height_gnd) / 8550.0)
    apparent = -(vel_a + vel_b) / 2
    normal = apparent - dot(apparent, unit) * unit
    speed = sqrt(dot(apparent, apparent) + 1e-24)  # smooth_norm of SymbolicAWEModels.jl
    half_drag = 0.25 * rho * drag.cd * speed * len * drag.diameter * normal
    return [pull + half_drag; -pull + half_drag]
end

"""Position (or velocity) of node i: a column of `free_values` (3 × nfree) for a free node,
`fixed` for a fixed one."""
Base.@propagate_inbounds function node(free_values, m, i, fixed)
    f = m.free[i]
    f == 0 && return fixed
    return SVector(free_values[1, f], free_values[2, f], free_values[3, f])
end

"""The twelve inputs of spring (a, b): pos_a, pos_b, vel_a, vel_b."""
Base.@propagate_inbounds function spring_inputs(position, velocity, m, (a, b))
    zero3 = zero(SVector{3, eltype(velocity)})
    return [node(position, m, a, m.start[a]); node(position, m, b, m.start[b])
            node(velocity, m, a, zero3); node(velocity, m, b, zero3)]
end

"""The accelerations of the free nodes (3 × nfree) from their positions and velocities."""
function (k::SaddleKernel)(position::AbstractMatrix, velocity::AbstractMatrix)
    m = k.mesh
    force = similar(position, promote_type(eltype(position), eltype(velocity)))
    @inbounds for f in axes(force, 2), c in 1:3
        force[c, f] = -k.damping[f] * velocity[c, f]
    end
    @inbounds for (s, ends) in enumerate(m.springs)
        forces = spring_forces(k, s, spring_inputs(position, velocity, m, ends))
        for (side, i) in enumerate(ends)
            f = m.free[i]
            f == 0 && continue
            for c in 1:3
                force[c, f] += forces[3side - 3 + c]
            end
        end
    end
    @inbounds for f in axes(force, 2)
        for c in 1:3
            force[c, f] *= k.inv_mass[f]
        end
        force[3, f] -= k.gravity
    end
    return force
end

"""The size of a matrix, symbolic or not; an error if its shape is not known, which the code made
by @register_array_symbolic allows for."""
matrix_size(x) = size(x)::NTuple{2, Int}
matrix_size(::Unknown) = throw(ArgumentError("the size of the matrix must be known"))

@register_array_symbolic (k::SaddleKernel)(position::AbstractMatrix, velocity::AbstractMatrix) begin
    size = matrix_size(position)
    eltype = promote_type(eltype(position), eltype(velocity))
    ndims = 2
end

"""The Jacobian, as a callable struct: the kernel and the plan of saddle/jacobian_plan.jl (two
sided: the 6 × 12 Jacobian of `spring_forces`, each entry with one place)."""
struct SaddleJacobian{K <: SaddleKernel}
    kernel::K
    kinematic::Vector{Int}
    diagonal::Vector{Int}
    drag::Vector{Float64}     # the world-frame damping over the mass, of each velocity row
    places::Matrix{Int}
    factors::Matrix{Float64}  # 1 over the mass of each spring Jacobian entry's row (0: fixed)
end

function (jac::SaddleJacobian)(J, u, _p, _t)
    k = jac.kernel
    m = k.mesh
    nfree = length(u) ÷ 6
    position = reshape(view(u, 1:3nfree), 3, nfree)
    velocity = reshape(view(u, 3nfree+1:6nfree), 3, nfree)
    values = nonzeros(J)
    fill!(values, 0.0)
    values[jac.kinematic] .= 1.0
    values[jac.diagonal] .= .-jac.drag
    @inbounds for (s, ends) in enumerate(m.springs)
        block = ForwardDiff.jacobian(x -> spring_forces(k, s, x),
                                     spring_inputs(position, velocity, m, ends))
        offset = 72 * (s - 1)
        for e in 1:72
            place = jac.places[1, offset + e]
            place > 0 && (values[place] += jac.factors[1, offset + e] * block[e])
        end
    end
    return nothing
end

"""The saddle as a System of two array equations, with its position and velocity arrays."""
function saddle_system(kernel, nfree)
    @variables position(t)[1:3, 1:nfree] velocity(t)[1:3, 1:nfree]
    eqs = [D(position) ~ velocity, D(velocity) ~ kernel(position, velocity)]
    @named saddle_form = System(eqs, t, [position, velocity], [])
    return complete(saddle_form), position, velocity
end

"""The ODE problem of mesh `m`, with the keyword arguments of `casadi_problem` in
saddle/saddle_casadi.jl: MTK's right-hand side of the kernel, the Jacobian of `SaddleJacobian`,
and the free nodes at rest at their start positions."""
function mtk_problem(saddle, m::Mesh; masses = fill(saddle.mass, count(>(0), m.free)),
                     gravity = 0.0, duration = DURATION, drag = nothing,
                     damping_per_mass = false)
    nfree = count(>(0), m.free)
    length(masses) == nfree || throw(ArgumentError("need one mass for each of the $nfree free nodes"))
    damping = damping_per_mass ? saddle.drag .* masses : fill(saddle.drag, nfree)
    kernel = SaddleKernel(m, 1 ./ masses, damping, Float64(gravity), drag)
    sys, position, velocity = saddle_system(kernel, nfree)
    # the state layout that the Jacobian assumes
    expected = [vec(collect(position)); vec(collect(velocity))]
    all(variable_index(sys, v) == i for (i, v) in enumerate(expected)) ||
        error("MTK's unknowns are not position[1:3, 1:nfree] and velocity[1:3, 1:nfree] in order")
    pattern, kinematic, diagonal, drag_over_mass, places, factors =
        jacobian_plan(m, saddle, masses; two_sided = true, damping)
    jac = SaddleJacobian(kernel, kinematic, diagonal, drag_over_mass, places, factors)
    generated = ODEFunction{true}(sys)
    time_gradient!(dT, _u, _p, _t) = (fill!(dT, 0.0); nothing)  # the system is autonomous
    f = ODEFunction{true}(generated.f; jac, tgrad = time_gradient!, jac_prototype = pattern,
                          sys = generated.sys, observed = generated.observed)
    u0 = zeros(6nfree)
    for i in eachindex(m.start)
        m.free[i] > 0 && (u0[3m.free[i]-2:3m.free[i]] = m.start[i])
    end
    return ODEProblem(f, u0, (0.0, duration), ModelingToolkit.MTKParameters(sys, []))
end

"""Rodas5P or FBDF with KLU on the whole matrix, or with _schur on its Schur complement."""
function solver(solver_name)
    method, linear = split(solver_name * "_klu", "_")[1:2]
    linsolve = linear == "klu" ? KLUFactorization() : linear == "schur" ? SchurKLU() :
               error("unknown linear solver $linear")
    return method == "fbdf" ? FBDF(; linsolve) : method == "rodas5p" ? Rodas5P(; linsolve) :
           error("solver must be rodas5p, fbdf, rodas5p_schur or fbdf_schur")
end

"""Position of node i at the end of the flight `sol`."""
final_position(m::Mesh, sol, i) = m.free[i] == 0 ? m.start[i] :
    SVector{3}(sol.u[end][3m.free[i]-2:3m.free[i]])

if abspath(PROGRAM_FILE) == @__FILE__
    case = yaml_case(ARGS)
    algorithm = solver(case.solver_name)
    local m, prob
    # the build time includes reading the mesh, as in saddle/saddle_from_yaml.jl
    build_seconds = @elapsed begin
        m, options = read_mesh(case.file, case.saddle; case.mesh_options...)
        prob = mtk_problem(case.saddle, m; options...)
    end
    first_seconds = @elapsed sol = fly(prob, algorithm; case.fly_options...)
    report_compile(build_seconds, first_seconds)
    seconds = minimum(@elapsed(fly(prob, algorithm; case.fly_options...)) for _ in 1:REPEATS)
    report(m, "mtk_array_yaml$(case.suffix)_$(case.solver_name)", case.grid, sol, seconds,
           i -> final_position(m, sol, i); case.rest_label)
end
