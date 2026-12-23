# A linear solver for LinearSolve that halves the system before KLU sees it, for the matrices of a
# mechanical system whose state is all positions, then all velocities (saddle/saddle_kernel.jl).
#
# The solvers' W = M/(γh) - J is then
#
#     W = [P  Q]    P, Q: diagonal (positions move at the velocities), n × n
#         [R  S]    R, S: the spring and damping terms, with the pattern of the mesh
#
# and W [x₁; x₂] = [b₁; b₂] is solved by eliminating the positions:
#
#     (S - R P⁻¹ Q) x₂ = b₂ - R P⁻¹ b₁,    x₁ = P⁻¹ (b₁ - Q x₂)
#
# The Schur complement S - R P⁻¹ Q has the pattern of S and R together, half the size of W and
# about half of its stored entries, and KLU fills it in less: 118,326 entries in the factors at
# grid size 20, against 200,752 for W. Which stored entry of W goes where is planned once; KLU's
# symbolic analysis is done once and kept.

using LinearSolve, SparseArrays, KLU
using LinearAlgebra: ldiv!
import LinearSolve: SciMLBase, LinearVerbosity

struct SchurKLU <: LinearSolve.AbstractFactorization end

mutable struct SchurFactors
    n::Int
    pslots::Vector{Int}       # place in nonzeros(W) of P's diagonal
    qslots::Vector{Int}       # and of Q's
    p::Vector{Float64}
    q::Vector{Float64}
    # the stored entries of W in R and S: their place in nonzeros(W), in nonzeros(schur), and
    # their column in 1:n, 0 for those of S (which need no scaling)
    from::Vector{Int}
    to::Vector{Int}
    column::Vector{Int}
    # R alone, for the right-hand side, by rows: row i's entries are rstart[i]:rstart[i+1]-1, with
    # their columns in 1:n, their places in nonzeros(W) and their values when last factored
    rstart::Vector{Int}
    rcols::Vector{Int}
    rslots::Vector{Int}
    rvalues::Vector{Float64}
    schur::SparseMatrixCSC{Float64, Int}
    factors::Union{Nothing, KLU.KLUFactorization{Float64, Int}}
    rhs::Vector{Float64}
    scaled::Vector{Float64}   # P⁻¹ b₁
end

function SchurFactors(W::SparseMatrixCSC)
    N = size(W, 1)
    iseven(N) || error("SchurKLU: the matrix must have as many positions as velocities")
    n = N ÷ 2
    pslots, qslots = zeros(Int, n), zeros(Int, n)
    entries = Tuple{Int, Int, Int, Int}[]  # (place in W, schur row, schur col, column to scale or 0)
    for col in 1:N, k in nzrange(W, col)
        row = rowvals(W)[k]
        if row <= n
            if col == row
                pslots[row] = k
            elseif col == row + n
                qslots[row] = k
            else
                error("SchurKLU: W[1:n, :] must be [P Q] with P and Q diagonal; entry ($row, $col)")
            end
        else
            push!(entries, (k, row - n, col <= n ? col : col - n, col <= n ? col : 0))
        end
    end
    all(>(0), pslots) && all(>(0), qslots) ||
        error("SchurKLU: the diagonals of P and Q must be stored")
    schur = sparse(getindex.(entries, 2), getindex.(entries, 3), 0.0, n, n)
    slot(row, col) = schur.colptr[col] - 1 + searchsortedfirst(
        view(rowvals(schur), nzrange(schur, col)), row)
    to = [slot(e[2], e[3]) for e in entries]
    inR = sort(filter(e -> e[4] > 0, entries); by = e -> (e[2], e[3]))
    rstart = cumsum([1; [count(e -> e[2] == i, inR) for i in 1:n]])
    return SchurFactors(n, pslots, qslots, zeros(n), zeros(n), getindex.(entries, 1), to,
                        getindex.(entries, 4), rstart, getindex.(inR, 3), getindex.(inR, 1),
                        zeros(length(inR)), schur, nothing, zeros(n), zeros(n))
end

function factor!(F::SchurFactors, W::SparseMatrixCSC)
    values, svalues = nonzeros(W), nonzeros(F.schur)
    @inbounds for i in 1:F.n
        F.p[i] = values[F.pslots[i]]
        F.q[i] = values[F.qslots[i]]
    end
    fill!(svalues, 0.0)
    @inbounds for e in eachindex(F.from)
        value, j = values[F.from[e]], F.column[e]
        svalues[F.to[e]] += j == 0 ? value : -value * F.q[j] / F.p[j]
    end
    @inbounds for e in eachindex(F.rslots)
        F.rvalues[e] = values[F.rslots[e]]
    end
    factors = F.factors
    if factors === nothing
        F.factors = klu(F.schur)
    else
        klu!(factors, F.schur)  # the symbolic analysis of the first factorization is kept
    end
    return F
end

function solve_factored!(x, F::SchurFactors, b)
    n, rhs, scaled = F.n, F.rhs, F.scaled
    @inbounds for i in 1:n
        scaled[i] = b[i] / F.p[i]
    end
    @inbounds for i in 1:n
        sum = b[n + i]
        for e in F.rstart[i]:F.rstart[i + 1] - 1
            sum -= F.rvalues[e] * scaled[F.rcols[e]]
        end
        rhs[i] = sum
    end
    ldiv!(something(F.factors), rhs)  # set by factor!
    @inbounds for i in 1:n
        x[n + i] = rhs[i]
        x[i] = (b[i] - F.q[i] * rhs[i]) / F.p[i]
    end
    return x
end

LinearSolve.init_cacheval(::SchurKLU, A::SparseMatrixCSC, _b, _u, _Pl, _Pr, _maxiters::Int, _abstol,
                          _reltol, _verbose::Union{Bool, LinearVerbosity},
                          _assumptions::OperatorAssumptions) = SchurFactors(A)

# jetls: disable-next=binding/unused/argument
function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::SchurKLU; kwargs...)
    if cache.isfresh  # a new matrix: factor it once, then solve with the factors until the next
        factor!(cache.cacheval, cache.A)
        cache.isfresh = false
    end
    solve_factored!(cache.u, cache.cacheval, cache.b)
    return SciMLBase.build_linear_solution(alg, cache.u, nothing, cache)
end
