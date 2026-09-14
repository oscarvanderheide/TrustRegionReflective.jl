module TrustRegionReflective

# Registered modules
using LinearAlgebra
using TimerOutputs
using CUDA # Added for CUDA.jl direct usage

"""
    struct TRFOptions{T<:Real}

Configuration options for the Trust Region Reflective (TRF) solver.

# Type Parameters
- `T<:Real`: The floating-point type for tolerances and ratios.

# Fields
- `max_iter_trf::Int`: The maximum number of iterations for the main Trust Region Reflective a
lgorithm.
- `max_iter_steihaug::Int`: The maximum number of iterations for the Steihaug-Toint conjugate 
gradient subproblem solver.
- `tol_steihaug::T`: The tolerance for the Steihaug-Toint subproblem. Iterations stop when t
he norm of the residual is below this tolerance.
- `init_scale_radius::T`: The initial scaling factor for the trust region radius, typically 
applied to the norm of the initial `x0`.
- `save_every_iter::Bool`: A boolean flag indicating whether to save intermediate results (e.g.
, `x`, `f`, `r`) at each iteration. This can be memory-intensive.
- `modified_reduction_for_ratio::Bool`: A boolean flag indicating whether to use a modified
reduction for the ratio calculation that takes into account the coleman li scaling factors.
- `ratio_for_chosen_step::Bool`: Whether the actual-to-predicted reduction ratio, and the trust
radius update it drives, use the step that was actually taken. The default (`false`) keeps the
historical behaviour of rating the Steihaug step instead, even when the bounds made the solver
take a reflected or shortened step: that step predicts at least as much reduction as the one
taken, so the ratio is underestimated and the radius shrinks earlier than the model deserves.
`true` matches scipy's `trf_bounds`, which rates the selected step.
- `projected_newton_step::Bool`: Whether the step selection also considers the inexact Newton
step with only its bound-violating components cut back to their bounds, next to the interior
Newton step that is scaled as a whole by its worst component. Off by default; see
`compute_projected_newton_step` for when it matters.
- `initial_radius::T`: An explicit initial trust radius. Zero (the default) keeps the usual
`init_scale_radius * norm(x0)`. A positive value lets a caller that drives the solver one
iteration at a time — an outer loop that changes the objective between iterations — continue
from the radius `SolverState.Δ` reported after the previous accepted step, instead of paying
for the rejected trial steps a reset radius would cause. The force-accept limit stays derived
from the default radius so it does not shrink with the warm start.
"""
@kwdef struct TRFOptions{T<:Real}
    max_iter_trf::Int = 20
    max_iter_steihaug::Int = 20
    tol_steihaug::T = 1E-6
    tol_convergence::T = 1E-6
    init_scale_radius::T = 0.1
    save_every_iter::Bool = false
    modified_reduction_for_ratio::Bool = false
    ratio_for_chosen_step::Bool = false
    projected_newton_step::Bool = false
    initial_radius::T = 0
end

# The seven-argument positional form predates `ratio_for_chosen_step`.
function TRFOptions(max_iter_trf::Int, max_iter_steihaug::Int, tol_steihaug::T, tol_convergence::T,
    init_scale_radius::T, save_every_iter::Bool, modified_reduction_for_ratio::Bool) where {T<:Real}
    return TRFOptions{T}(max_iter_trf, max_iter_steihaug, tol_steihaug, tol_convergence,
        init_scale_radius, save_every_iter, modified_reduction_for_ratio, false, false, zero(T))
end

# The eight-argument positional form predates `projected_newton_step`.
function TRFOptions(max_iter_trf::Int, max_iter_steihaug::Int, tol_steihaug::T, tol_convergence::T,
    init_scale_radius::T, save_every_iter::Bool, modified_reduction_for_ratio::Bool,
    ratio_for_chosen_step::Bool) where {T<:Real}
    return TRFOptions{T}(max_iter_trf, max_iter_steihaug, tol_steihaug, tol_convergence,
        init_scale_radius, save_every_iter, modified_reduction_for_ratio, ratio_for_chosen_step,
        false, zero(T))
end

# The nine-argument positional form predates `initial_radius`.
function TRFOptions(max_iter_trf::Int, max_iter_steihaug::Int, tol_steihaug::T, tol_convergence::T,
    init_scale_radius::T, save_every_iter::Bool, modified_reduction_for_ratio::Bool,
    ratio_for_chosen_step::Bool, projected_newton_step::Bool) where {T<:Real}
    return TRFOptions{T}(max_iter_trf, max_iter_steihaug, tol_steihaug, tol_convergence,
        init_scale_radius, save_every_iter, modified_reduction_for_ratio, ratio_for_chosen_step,
        projected_newton_step, zero(T))
end

"""
    struct SolverState

Represents the state of the optimization algorithm at a given iteration.

# Fields
- `x`: History of parameter vectors (stored as columns in a matrix).
- `f`: History of objective function values (stored as a vector).
- `r`: History of residual vectors (stored as columns in a matrix).
- `t`: History of elapsed times (stored as a vector).
- `Δ`: The trust radius after the most recent accepted step, for warm-starting a new solve
  through `TRFOptions.initial_radius`.
"""
mutable struct SolverState
    x
    f
    r
    t
    Δ
end
SolverState(x, f, r, t) = SolverState(x, f, r, t, nothing)

"""
    HessianOperator(multiply, quadratic_form)

Matrix-free Hessian with separate full-product and scalar-quadratic operations. The scalar
operation may evaluate `x' * H * x` without forming `H * x`; the generic solver falls back to
a full product for Hessians that do not provide one.
"""
struct HessianOperator{M,Q}
    multiply::M
    quadratic_form::Q
end

"""Apply the full matrix-free Hessian product."""
Base.:*(H::HessianOperator, x) = H.multiply(x)

"""Apply the full matrix-free Hessian product through the callable interface."""
(H::HessianOperator)(x) = H.multiply(x)

"""Evaluate the Hessian quadratic form without requiring a full Hessian product."""
hessian_quadratic_form(H::HessianOperator, x) = H.quadratic_form(x)

"""Evaluate `x' * H * x` through a full Hessian product when no shortcut is available."""
function hessian_quadratic_form(H, x)
    Hx = H * x
    value = x' * Hx
    Hx === x || release!(Hx)
    return value
end

include("utils.jl")
include("solver.jl")
include("steihaug.jl")

export trust_region_reflective, TRFOptions, HessianOperator, hessian_quadratic_form

end # module
