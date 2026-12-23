# The sparse pattern of the saddle's Jacobian and the places of the spring Jacobians in it, for a
# state of the free nodes' positions, three each, then their velocities. Shared by
# saddle/saddle_casadi.jl and saddle/saddle_from_yaml_mtk.jl. Needs saddle/mesh.jl and SparseArrays.

"""State index of component c (1 to 3) of node i's position (offset 0) or velocity (offset
3nfree); 0 for a fixed node."""
index(m, i, c, offset) = m.free[i] == 0 ? 0 : offset + 3m.free[i] - 3 + c

"""The Jacobian's sparse pattern (with its diagonal, so that the solvers' W = M/(γh) - J shares
it), the places of the kinematic block d(pos)/d(vel) = I and of the diagonal of the velocity
block (the world-frame damping) in it, with the damping over the mass of each velocity row, and
for every entry of the spring Jacobians (in their column-major order) its place in the pattern
and its factor: the sign over the mass of the node of its row (0: a fixed node). With
`two_sided`, the spring Jacobians are 6 × 12, rows 1 to 3 for the first node and 4 to 6 for the
second, each entry with one place (the second place is 0)."""
function jacobian_plan(m::Mesh, saddle, masses; two_sided = false,
                       damping = fill(saddle.drag, length(masses)))
    nfree = count(>(0), m.free)
    # input j (1 to 12) of spring k = (a, b): (pos_a, pos_b, vel_a, vel_b)
    column((a, b), j) = index(m, isodd(cld(j, 3)) ? a : b, mod1(j, 3), j > 6 ? 3nfree : 0)
    pairs = two_sided ?
        [((index(m, ends[cld(r, 3)], mod1(r, 3), 3nfree), column(ends, j), 1.0), (0, 0, 0.0))
         for ends in m.springs for j in 1:12 for r in 1:6] :
        [((index(m, ends[1], i, 3nfree), column(ends, j), 1.0),
          (index(m, ends[2], i, 3nfree), column(ends, j), -1.0))
         for ends in m.springs for j in 1:12 for i in 1:3]
    entries = [pair[side] for pair in pairs for side in 1:2]
    used = [e for e in entries if e[1] > 0 && e[2] > 0]
    pattern = sparse([1:6nfree; 1:3nfree; first.(used)],
                     [1:6nfree; 3nfree+1:6nfree; getindex.(used, 2)], 0.0)
    slot(row, col) = pattern.colptr[col] - 1 +
                     searchsortedfirst(view(rowvals(pattern), nzrange(pattern, col)), row)
    places = [row > 0 && col > 0 ? slot(row, col) : 0 for (row, col, _) in entries]
    mass(row) = masses[cld(row - 3nfree, 3)]  # of the node of velocity row `row`
    factors = [row > 0 && col > 0 ? sign / mass(row) : 0.0 for (row, col, sign) in entries]
    velocities = 3nfree+1:6nfree
    return pattern, slot.(1:3nfree, velocities), slot.(velocities, velocities),
           [damping[cld(row - 3nfree, 3)] for row in velocities] ./ mass.(velocities),
           reshape(places, 2, :), reshape(factors, 2, :)
end
