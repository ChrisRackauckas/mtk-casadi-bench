# Reading the saddle form from the files of SymbolicAWEModels.jl (saddle/data/, copied from its
# data/saddle_form/), and the command line of the scripts that fly it: saddle/saddle_from_yaml.jl
# (CasADi) and saddle/saddle_from_yaml_mtk.jl (the array version of MTK). See
# saddle/saddle_from_yaml.jl for what is read from which file. Needs saddle/mesh.jl.

using YAML

"""Value `key` of the dictionary `d` of `file`, an error if it has none."""
required(d, key, file) = haskey(d, key) ? d[key] : error("$file: params has no $key")

"""The settings named by the project file `system.yaml` in `directory`: sample_freq [Hz], the
solver's name in lower case, abs_tol and rel_tol, for the drag of the springs cd_tether, the
air density at 15 °C at the ground rho0 [kg/m³] and height_gnd [m], and the density of the
springs rho_tether [kg/m³]."""
function read_settings(directory)
    system = YAML.load_file(joinpath(directory, "system.yaml"))["system"]
    file = joinpath(directory, system["sim_settings"])
    data = YAML.load_file(file)
    sample_freq = Float64(data["system"]["sample_freq"])
    abstol, reltol = Float64(data["solver"]["abs_tol"]), Float64(data["solver"]["rel_tol"])
    all(>(0), (sample_freq, abstol, reltol)) ||
        error("$file: sample_freq, abs_tol and rel_tol must be positive")
    environment = data["environment"]
    # as AtmosphericModels.jl: rho_0 at temp_ref, scaled to 15 °C
    rho0 = (15.0 + 273.15) / (Float64(environment["temp_ref"]) + 273.15) * Float64(environment["rho_0"])
    return (; sample_freq, solver = lowercase(data["solver"]["solver"]), abstol, reltol,
            cd_tether = Float64(data["tether"]["cd_tether"]), rho0,
            rho_tether = Float64(data["tether"]["rho_tether"]),
            height_gnd = Float64(get(environment, "height_gnd", 0.0)))
end

"""The default mesh file: the `structural_geometry` of the project file in `directory`."""
default_mesh(directory) =
    joinpath(directory, YAML.load_file(joinpath(directory, "system.yaml"))["system"]["structural_geometry"])

"""The physical parameters of the `params` of a mesh file as a `Saddle`, its acceleration of
gravity [m/s²], its number of steps and the diameter of its springs [m]. With `bench`, the rest
lengths are those of SADDLE_REST."""
function read_params(file; bench = false)
    params = YAML.load_file(file)["params"]
    value(key) = Float64(required(params, key, file))
    value("compression_frac") == 1 || error("$file: compression_frac must be 1")
    value("v_wind") == 0 || error("$file: v_wind must be 0, there is no wind here")
    prestretch = required(params, "prestretch", file)
    prestretch isa Bool || error("$file: prestretch must be true or false")
    rest = bench ? Saddle().rest : prestretch ? 0.0 : value("rest_length")
    saddle = Saddle(; mass = value("mass"), unit_stiffness = value("unit_stiffness"),
                    unit_damping = value("unit_damping"), rest, drag = value("world_frame_damping"))
    n_steps = required(params, "n_steps", file)
    n_steps isa Integer && n_steps > 0 || error("$file: n_steps must be a positive integer")
    return saddle, value("g_earth"), n_steps, value("diameter")
end

"""The mesh of a mesh file (its nodes' start positions, which of them are free, numbered in the
order of the file, and its springs, as pairs of one-based node indices) with the parameters of
`saddle`, and the keyword arguments of `casadi_problem` and `mtk_problem`: the masses of the free
nodes, `gravity`, `duration`, `drag` and `damping_per_mass`. With `spring_mass` [kg/m], the mass
per length of the springs, each free node also carries half the mass of each of its springs."""
function read_mesh(file, saddle; gravity, duration, drag, damping_per_mass, spring_mass = 0.0)
    data = YAML.load_file(file)
    offset = get(data, "one_based", true) ? 0 : 1
    nodes = data["nodes"]
    params = get(data, "params", Dict())
    # the number of nodes, optional: checked if given
    if haskey(params, "n") && params["n"] != length(nodes)
        error("params.n is $(params["n"]), but the file has $(length(nodes)) nodes")
    end
    start = [SVector{3, Float64}(node["x"], node["y"], node["z"]) for node in nodes]
    fixed = [get(node, "fixed", false) for node in nodes]
    masses = [Float64(get(node, "mass", saddle.mass)) for (i, node) in enumerate(nodes) if !fixed[i]]
    all(>(0), masses) || error("every free node needs a positive mass")
    ends = [(Int(c["i"]) + offset, Int(c["j"]) + offset) for c in data["connections"]]
    for (a, b) in ends
        all(in(eachindex(nodes)), (a, b)) || error("spring ($a, $b) joins a node that is not in the file")
    end
    free = zeros(Int, length(nodes))
    free[.!fixed] .= 1:count(.!fixed)
    mesh = Mesh(start, free, ends, saddle)
    for ((a, b), rest) in zip(mesh.springs, mesh.rest), node in (a, b)
        free[node] > 0 && (masses[free[node]] += spring_mass * rest / 2)
    end
    return mesh, (; masses, gravity, duration, drag, damping_per_mass)
end

"""The case given by the command line `args` ([file.yaml] [solver] [bench]) and the files in
`directory`: the mesh file, the solver's name, `bench`, the `Saddle`, the options of `fly`, the
label of the rest lengths, the grid size (the file name if it has none), the suffix of the
variant's name and the keyword arguments of `read_mesh`."""
function yaml_case(args, directory = joinpath(@__DIR__, "data"))
    settings = read_settings(directory)
    file = isempty(args) ? default_mesh(directory) : args[1]
    solver_name = length(args) > 1 ? args[2] : settings.solver
    options = args[3:end]
    issubset(options, ("bench",)) || error("the only option after the solver is bench")
    bench = "bench" in options
    saddle, gravity, n_steps, diameter = read_params(file; bench)
    duration = bench ? DURATION : n_steps / settings.sample_freq
    # as next_step! of SymbolicAWEModels.jl: the solver stops at every sample, 1 / sample_freq
    fly_options = bench ? (;) : (; abstol = settings.abstol, reltol = settings.reltol,
                                   dt = 1 / settings.sample_freq,
                                   tstops = (1:n_steps) ./ settings.sample_freq)
    rest_label = bench ? SADDLE_REST : saddle.rest > 0 ? "rest_length" : "prestretch"
    # the grid size, from the file name, for bin/bench.py; the file name for other files
    m = match(r"gridsize(\d+)\.yaml$", basename(file))
    grid = m === nothing ? basename(file) : parse(Int, something(m[1]))
    # the drag of the springs and the world-frame damping per unit mass of SymbolicAWEModels.jl,
    # or with bench no drag and the damping [Ns/m] of mesh.jl
    drag = bench || settings.cd_tether == 0 ? nothing :
           (; settings.rho0, settings.height_gnd, cd = settings.cd_tether, diameter)
    spring_mass = bench ? 0.0 : settings.rho_tether * π * (diameter / 2)^2
    return (; file, solver_name, bench, saddle, fly_options, rest_label, grid,
            suffix = bench ? "_bench" : "",
            mesh_options = (; gravity, duration, drag, damping_per_mass = !bench, spring_mass))
end
