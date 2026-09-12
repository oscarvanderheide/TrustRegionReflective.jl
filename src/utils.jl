"""
    release!(x)

Hand a device temporary back to the allocator now rather than after a garbage collection.

The solver's vectors are 100 MB each on a large 3D problem and the step selection makes
dozens of them per call. CUDA.jl only reclaims them when a collection runs, and it runs one
— a full one when the first does not suffice — whenever an allocation fails against a full
pool. Freeing a local at its last use keeps the pool from filling with garbage in the first
place. Only ever called on temporaries this package allocated itself and holds the last
reference to; a no-op for host arrays.
"""
release!(x::CuArray) = CUDA.unsafe_free!(x)
release!(x) = nothing

"""
    all_within_bounds(x, LB, UB, tol=0.0)

Check if all elements of `x` are within the corresponding lower bounds `LB` and upper bounds `UB`, with a numerical tolerance `tol`.

# Arguments
- `x::AbstractVector{T}`: The vector to be checked.
- `LB::AbstractVector{T}`: The lower bounds.
- `UB::AbstractVector{T}`: The upper bounds.
- `tol::Real`: Numerical tolerance for boundary checks.

# Returns
- `true` if all elements of `x` are within the bounds, `false` otherwise.
"""
function all_within_bounds(x::T, LB::T, UB::T, tol=0.0) where {T<:AbstractVector{<:Real}}

    if length(x) != length(LB) || length(x) != length(UB)
        error("    all_within_bounds: Lengths of x, LB, and UB do not match")
    end

    # One reduction rather than five broadcast temporaries: with a Float64 `tol` the
    # broadcasts also promoted every Float32 bound to a fresh Float64 array.
    tolerance = convert(eltype(x), tol)
    return mapreduce((xi, lb, ub) -> (xi >= lb - tolerance) & (xi <= ub + tolerance), &,
        x, LB, UB; init=true)
end

"""
    snap_to_bounds(x, LB, UB, eps_tol)

Snap elements of `x` that are slightly out of bounds (defined by `tol`) to the bounds.

# Arguments
- `x::AbstractVector{T}`: The vector to be modified.
- `LB::AbstractVector{T}`: The lower bounds.
- `UB::AbstractVector{T}`: The upper bounds.
- `tol::Real`: Numerical tolerance for boundary checks.

# Returns
- `x_fixed`: A (potentially) modified version of `x`.
"""
function snap_to_bounds(x_original::AbstractVector{T}, LB, UB, tol = sqrt(eps(eltype(T)))) where {T<:Real}
    x = copy(x_original)

    # Create masks for elements that need snapping
    # snap_to_lb_idx = (x .< LB) .& (x .> LB .- tol)
    # snap_to_ub_idx = (x .> UB) .& (x .< UB .+ tol)

    snap_to_lb_idx = (LB .- tol ) .< x .< LB
    snap_to_ub_idx = UB .< x .< (UB .+ tol)

    # Apply snapping where needed
    x = ifelse.(snap_to_lb_idx, LB, x)
    x = ifelse.(snap_to_ub_idx, UB, x)

    return x
end

"""
    stepsize_to_bound_feasible_region(x, s, LB, UB)

The function computes a the smallest positive scalar stepsize, such that `x + stepsize * s` is on the bound.
- `x::AbstractVector`: The current point.
- `s::AbstractVector`: The search direction.
- `LB::AbstractVector`: The lower bounds for each element of `x`.
- `UB::AbstractVector`: The upper bounds for each element of `x`.

Returns a tuple `(stepsize, boundary_hit)`:
- `stepsize`: The minimum stepsize to reach the feasible region.
- `boundary_hit`: An array indicating which boundaries are hit (0: bound not hit, -1: lower bound hit, 1: upper bound hit).
"""
function stepsize_to_bound_feasible_region(x::T, s::T, LB::T, UB::T) where {T<:AbstractVector{<:Real}}

    # Check that initially x is within the bounds
    if !all_within_bounds(x, LB, UB)
        # Try to snap x to bounds if it's at least very close
        x = snap_to_bounds(x, LB, UB)
        # Check if snapping fixed the issue
        if !all_within_bounds(x, LB, UB)
            @warn "    x out of bound and its more than just rounding errors"
            x = snap_to_bounds(x, LB, UB, Inf)
        end
    end

    # Special case: if s is all zeros, return Inf (no movement needed to reach boundary)
    if all(iszero, s)
        boundary_hit = parent(s .!= s)  # all-false mask matching s's array type
        return convert(eltype(x), Inf), boundary_hit
    end

    # One fused broadcast rather than logical indexing. On a GPU, `steps[non_zero] = ...`
    # materialises the index vector — `findall` over the mask, one Int64 per entry — and gathers
    # a temporary for each of the six indexed reads, so at 4 × 10^7 unknowns that single line
    # asked for roughly a gigabyte of scratch and was where a large solve ran out of memory.
    #
    # `ifelse` is a function, so both arms are evaluated and the division by a zero `s` still
    # happens; its ±Inf (or NaN, when the bound is exactly at x) is discarded rather than
    # propagated, which is why the result matches the indexed version entry for entry.
    infinity = convert(eltype(x), Inf)
    steps = similar(x)
    @. steps = ifelse(s == 0, infinity, max((LB - x) / s, (UB - x) / s))

    # Compute the minimum stepsize
    stepsize = minimum(steps)

    # Check that stepsize is positive
    if stepsize < 0
        error("    stepsize_to_bound_feasible_region: Negative stepsize encountered")
        return
    end

    # Identify which boundaries are hit
    boundary_hit = (steps .== stepsize)
    boundary_hit = parent(boundary_hit)
    release!(steps)

    return stepsize, boundary_hit
end

"""
    positive_stepsize_to_bound_trust_region(x::V{T}, p::V{T}, trust_radius::T)

Compute the positive stepsize `τ` such that the norm of `x + τ * p` equals the `trust_radius`. This is done by solving the quadratic equation `norm(x + τ * p)^2 = trust_radius^2` for `τ`.

# Arguments
- `x::AbstractVector{T}`: The current point.
- `p::AbstractVector{T}`: The search direction.
- `trust_radius::T`: The trust radius.

# Returns
- `τ::T`: The positive stepsize to reach the trust region boundary.
"""
function positive_stepsize_to_bound_trust_region(x::V, p::V, trust_radius::T) where {V<:AbstractVector{T}} where {T}
    if trust_radius <= 0
        error("    positive_stepsize_to_bound_trust_region: Trust radius must be positive")
    end

    # Solve along the *normalized* direction rather than through the coefficients of the
    # raw quadratic. Writing the equation in terms of `norm(p)^2` throws away the small-‖p‖
    # regime in Float32: a direction of norm 1e-4 squares to 1e-8, below `eps(Float32)`, so
    # a guard against a (near-)zero direction fires on a step of τ ≈ 8.8e3 that is perfectly
    # representable. The `Inf` it returned then poisoned `z + τ * d` into `NaN`. Every
    # quantity below stays at the scale of the geometry (‖x‖ and the radius) instead of its
    # square, so no threshold on ‖p‖ is needed at all.
    p_norm = norm(p)

    # Only a direction that cannot be normalized at all fails to reach the boundary.
    if !isfinite(p_norm) || p_norm <= floatmin(T)
        return convert(T, Inf)
    end

    # With `s = τ * ‖p‖` and `p̂ = p / ‖p‖`, solving ‖x + s p̂‖ = Δ gives
    # `s = -⟨x, p̂⟩ + sqrt(⟨x, p̂⟩² + Δ² - ‖x‖²)`.
    x_norm = norm(x)
    xp = dot(x, p) / p_norm

    # `Δ² - ‖x‖²` as a difference of squares cancels catastrophically exactly where this is
    # called from — with the iterate sitting on the trust boundary, ‖x‖ ≈ Δ. The factored
    # form keeps the leading digits.
    gap = (trust_radius - x_norm) * (trust_radius + x_norm)
    disc = xp^2 + gap
    disc = max(disc, zero(T))

    # For outward directions, rationalize the small positive root: subtracting xp
    # from sqrt(disc) loses digits when x is already close to the boundary.
    distance = xp > 0 ? gap / (sqrt(disc) + xp) : -xp + sqrt(disc)
    τ = distance / p_norm

    if τ < 0
        error("    positive_stepsize_to_bound_trust_region: Negative stepsize encountered")
    end

    return τ
end

"""
    function adjust_trust_radius(
        current_ratio::T,
        step::AbstractVector{T},
        Δ::T,
    ) where {T<:Real}

Adjust the trust region radius based on the current ratio of actual reduction to predicted reduction in the cost.

The function shrinks the radius to 0.25 * norm(step) if the ratio is below 0.25. It doubles the radius if the ratio is above 0.75 and the step is close to the trust region boundary. Otherwise keeps the radius unchanged. This matches the scipy update_tr_radius strategy.

# Arguments
- `current_ratio`: The current ratio of actual to predicted reduction.
- `step`: The current step vector.
- `Δ`: The current trust region radius.

# Returns
- The adjusted trust region radius.
"""
function adjust_trust_radius(
    current_ratio::T,
    step::AbstractVector{T},
    Δ::T,
) where {T<:Real}

    # @info "Norm of step: $(norm(step)), Trust Radius: $(Δ)"

    norm_step = round(norm(step), digits=2)

    if norm_step > T(1.01) * round(Δ, digits=2)
        error("    adjust_trust_radius: Norm of step ($norm_step) is greater than trust radius ($(round(Δ, digits=2)))")
    end

    step_norm = norm(step)

    if current_ratio < T(0.25) # The trust region is too large. Shrink to 1/4 of step norm.
        Δ = max(T(0.25) * step_norm, eps(T))

    elseif (current_ratio > T(0.75)) && (step_norm > (T(0.95) * Δ))
        # The trust region seems to be too small. Increase the radius.
        Δ = 2 * Δ

    else # The trust region seems to be fine. Keep the radius the same.
    end

    return Δ
end

"""
    build_steihaug_preconditioner(H⁻¹_approx, D)

Build the preconditioner used by Steihaug CG in the scaled trust-region
subproblem. `nothing` means no preconditioning. Otherwise, `H⁻¹_approx` is
interpreted as an original-space inverse-Hessian approximation and transformed
to scaled-space coordinates.
"""
function build_steihaug_preconditioner(::Nothing, D)
    return identity
end

function build_steihaug_preconditioner(H⁻¹_approx, D)
    # The scaled Hessian is `D H D + C`, and `D⁻¹ H⁻¹ D⁻¹` approximates its inverse only where
    # the Coleman-Li term `C` is negligible. Close to a bound `D → 0` while `C = |g|` stays,
    # so the true scaled curvature there is `C`, not `D² H`, and dividing by `D` twice would
    # amplify exactly the components the scaling is meant to hold still — a preconditioned
    # Steihaug then spends its iterations on near-bound unknowns and the rest barely move.
    # Flooring `D` at one keeps those components inert: unbounded unknowns have `D = 1` and
    # interior bounded ones more, so only the ones within a unit of their bound are touched.
    D⁻¹ = map(d -> inv(max(d, one(d))), D)
    return function (y)
        scaled = D⁻¹ .* y
        # The product is a fresh vector, so the outer scaling can go in place.
        preconditioned = H⁻¹_approx * scaled
        preconditioned === scaled || release!(scaled)
        return preconditioned .*= D⁻¹
    end
end

"""
    function coleman_li_scaling_factors(x, g, LB, UB)

First-Order optimality condition in the case of box constraints is:

D^2 .* g(x) = v(x) .* g(x) = 0,

with g the gradient of f and v containing scaling factors based on distances to the boundaries to which -g points. The scaling factors in v make it more difficult to get onto the boundary during the reconstruction.

# Arguments
- `x::AbstractVector{<:Real}`: The current parameter estimates.
- `g::AbstractVector{<:Real}`: The gradient of the objective function w.r.t. x.
- `LB::AbstractVector{<:Real}`: Lower bounds for the parameters.
- `UB::AbstractVector{<:Real}`: Upper bounds for the parameters.

# Returns
- `v::AbstractVector{<:Real}`: The scaling factors calculated based on the distance to the boundaries.
- `dv::AbstractVector{<:Real}`: The partial derivatives of `v`

# Example
"""
function coleman_li_scaling_factors(x::T, g::T, LB::T, UB::T) where {T<:AbstractVector{<:Real}}

    # Check that initially x is within the bounds
    if !all_within_bounds(x, LB, UB)
        # Try to snap x to bounds if it's at least very close
        x = snap_to_bounds(x, LB, UB)
        # Check if snapping fixed the issue
        if !all_within_bounds(x, LB, UB)
            @warn "    x out of bound and its more than just rounding errors"
            x = snap_to_bounds(x, LB, UB, Inf)
        end
    end

    # Parameters whose gradient points at a finite upper bound get the distance to that bound,
    # those pointing at a finite lower bound the distance to it, and the rest 1. Strict
    # inequalities so that g = 0 keeps v = 1 (matching scipy); the two cases exclude each other.
    #
    # Two fused broadcasts rather than logical indexing: on a GPU every `v[mask] = ...` is a
    # `findall` over the mask plus a gather or scatter, and at 2.5 × 10^7 unknowns the eight
    # of them cost a quarter of a second per iteration.
    one_ = one(eltype(x))
    v = @. ifelse((g < 0) & (UB < Inf), UB - x, ifelse((g > 0) & (LB > -Inf), x - LB, one_))

    # Check if any of the distances are negative
    if any(v .< 0)
        error("Somehow v has negative values")
    end

    # Compute the partial derivatives of the distances
    dv = @. ifelse((g < 0) & (UB < Inf), -one_, ifelse((g > 0) & (LB > -Inf), one_, zero(one_)))

    return v, dv
end

"""
    evaluate_quadratic(H, g, s) where {T<:Real}

Evaluate the quadratic approximation to the objective `f`. The rational (1//2) is used to avoid unwanted conversion of the result to `Float64`.

# Arguments
- `H::Function`: The Hessian matrix.
- `g::AbstractVector{T}`: The gradient vector.
- `s::AbstractVector{T}`: The input vector.

# Returns
- `value::Real`: The value of the quadratic approximation to `f(s)`.
"""
function evaluate_quadratic(H, g::T, s::T) where {T<:AbstractVector{<:Real}}
    return quadratic_value(g, s, H(s))
end

"""
    quadratic_value(g, s, Hs)

`evaluate_quadratic` with the Hessian product `Hs = H(s)` already in hand. The step selection
reuses one product across every candidate it scores, because each candidate is a multiple or a
sum of directions whose products are known, and the Hessian product is the expensive operation
of the whole solver.
"""
function quadratic_value(g::T, s::T, Hs::AbstractVector{<:Real}) where {T<:AbstractVector{<:Real}}
    return g' * s + (1 // 2) * (s' * Hs)
end

"""Evaluate `x' * H(x)` for a callable Hessian and release its temporary product."""
function callable_hessian_quadratic_form(H, x)
    Hx = H(x)
    value = x' * Hx
    Hx === x || release!(Hx)
    return value
end

"""
    build_quadratic_1d(
        H,
        g::AbstractVector{T},
        s::AbstractVector{T},
        s0::AbstractVector{T}
    ) where {T<:Real}

Parameterize a multivariate quadratic function along a line. The rational (1//2) is used to avoid unwanted conversion of the result to `Float64`.

# Arguments
- `H::Function`: The Hessian matrix.
- `g::AbstractVector{<:Real}`: The gradient vector.
- `s::AbstractVector{<:Real}`: The direction vector.
- `s0::AbstractVector{<:Real}`: The starting point vector.

# Returns
- `a::Real`: The coefficient of the quadratic term.
- `b::Real`: The coefficient of the linear term.
- `c::Real`: The constant term.
"""
function build_quadratic_1d(H, g::T, s::T, s0::T) where {T<:AbstractVector{<:Real}}
    return build_quadratic_1d(g, s, H(s), s0, H(s0))
end

"""
    build_quadratic_1d(g, s, Hs, s0, Hs0)

`build_quadratic_1d` with both Hessian products supplied: `Hs = H(s)` and `Hs0 = H(s0)`.
"""
function build_quadratic_1d(g::T, s::T, Hs::AbstractVector{<:Real}, s0::T, Hs0::AbstractVector{<:Real}) where {T<:AbstractVector{<:Real}}
    # Parameterize a multivariate quadratic function along a line.
    # f(t) = (1/2) * (s0 + s*t)' * H * (s0 + s*t) + g' * (s0 + s*t)

    a = (1 // 2) * s' * Hs
    b = g' * s + s' * Hs0
    c = g' * s0 + (1 // 2) * s0' * Hs0

    return a, b, c

end

"""
    minimize_quadratic_1d(a::T, b::T, lb::T, ub::T, c::T) where T <: Real

Minimize a 1-dimensional quadratic function subject to bounds.

The function minimizes the quadratic function `t -> at² + bt + c` subject to the bounds `lb <= t <= ub`. The minimum is either found on the boundary, or at the point where the gradient vanishes (`-0.5b/a`).

# Arguments
- `a::Real`: The coefficient of `t²`.
- `b::Real`: The coefficient of `t`.
- `lb::Real`: The lower bound for `t`.
- `ub::Real`: The upper bound for `t`.
- `c::Real`: The constant term.

# Returns
- `argument::real`: The value of `t` that minimizes the function.
- `minval::Real`: The minimum value of the function.
"""
function minimize_quadratic_1d(a::T, b::T, lb::T, ub::T, c::T) where {T<:Real}

    # Initialize the possible values of t
    t = [lb, ub]

    # If a is not zero, check if the extremum of the function is within the bounds
    if a != 0
        extremum = -(1 // 2) * b / a
        if lb < extremum < ub
            push!(t, extremum)
        end
    end

    # Compute the function values at the possible values of t
    y = @. a * t^2 + b * t + c

    # Find the minimum function value and the corresponding value of t
    # Use argmin which handles NaN correctly (NaN != NaN breaks findfirst)
    idx = argmin(y)
    return t[idx], y[idx]
end

"""
    stepsizes_to_bound_trust_region(x::AbstractVector{T}, s::AbstractVector{T}, trust_radius::T) where {T<:Real}

Find the intersection of the line t-> x + t*s with the boundary of the trust region.

This function solves the quadratic equation with respect to t:
||(x + s*t)||^2 = trust_radius^2.
Returns [t-, t+], the negative and positive roots.

# Arguments
- `x::AbstractVector{<:Real}`: The current point.
- `s::AbstractVector{<:Real}`: The direction vector.
- `trust_radius::Real`: The trust region radius.

# Returns
- `t⁻::Real`: The negative root of the quadratic equation.
- `t⁺::Real`: The positive root of the quadratic equation.

# Raises
- `ValueError` if `s` is zero or `x` is not within the trust region.
"""
function stepsizes_to_bound_trust_region(x::V, s::V, trust_radius::T) where {V<:AbstractVector{T}} where {T<:Real}


    if iszero(s)
        error("    stepsizes_to_bound_trust_region: step s can't be zero")
    end

    a = s' * s
    b = x' * s
    c = x' * x - trust_radius^2

    if c > 0
        error("     stepsizes_to_bound_trust_region: x itself is not within the trust region")
    end

    # Root from one fourth of the discriminant.
    disc = b * b - a * c
    # Clamp to zero to guard against tiny negative values from floating-point error
    d = sqrt(max(disc, zero(disc)))

    # Computations below avoid loss of significance, see "Numerical Recipes".
    q = -(b + abs(d) * sign(b))

    # Guard against q = 0 (happens when b = 0 and x is on trust boundary).
    # Fall back to the standard quadratic formula in that case.
    if abs(q) < eps(T) * (abs(b) + abs(d) + one(T))
        # Standard formula: t = (-b ± d) / a
        t⁻ = (-b - d) / a
        t⁺ = (-b + d) / a
    else
        t¹ = q / a
        t² = c / q

        if t¹ < t²
            t⁻ = t¹
            t⁺ = t²
        else
            t⁻ = t²
            t⁺ = t¹
        end
    end

    return t⁻, t⁺
end

"""
    compute_newton_step(x, gn, ĝ, Ĥ, LB, UB)

Compute and evaluate the full Inexact Newton step if feasible.

# Arguments
- `x`: The current point.
- `gn`: The Inexact Newton direction.
- `ĝ`: The scaled gradient vector.
- `Ĥ`: The scaled Hessian function.
- `LB`: Lower bounds for variables.
- `UB`: Upper bounds for variables.

# Returns
- `is_feasible`: Boolean indicating if step is feasible.
- `step`: The Newton step if feasible, otherwise nothing.
- `step_hat`: The scaled Newton step if feasible, otherwise nothing.
- `step_value`: The quadratic value if feasible, otherwise nothing.
- `step_quadratic`: The Hessian quadratic form at `step_hat`.
"""
function compute_newton_step(
    x::AbstractVector{T},
    gn::AbstractVector{T},
    gn_hat::AbstractVector{T},
    g_hat::AbstractVector{T},
    H_hat,
    LB::AbstractVector{T},
    UB::AbstractVector{T};
    H_hat_gn_hat::AbstractVector{T}=H_hat(gn_hat),
) where {T<:Real}
    gn_quadratic = gn_hat' * H_hat_gn_hat
    if all_within_bounds(x + gn, LB, UB)
        step_value = g_hat' * gn_hat + (1 // 2) * gn_quadratic
        @debug "Full Inexact Newton step is feasible"
        return true, gn, gn_hat, step_value, gn_quadratic
    end
    return false, zero(gn), zero(gn_hat), convert(T, Inf), gn_quadratic
end


"""
    compute_reflected_step(x, gn, gn_hat, ĝ, Ĥ, D, trust_radius, theta, LB, UB)

Compute the Reflected Inexact Newton step.

# Arguments
- `x`: The current point.
- `gn`: The Inexact Newton direction.
- `gn_hat`: The scaled Inexact Newton direction.
- `ĝ`: The scaled gradient vector.
- `Ĥ`: The scaled Hessian function.
- `D`: The scaling vector.
- `trust_radius`: The trust region radius.
- `theta`: Safety factor for feasibility (< 1).
- `LB`: Lower bounds for variables.
- `UB`: Upper bounds for variables.

# Returns
- `step`: The reflected step vector.
- `step_hat`: The scaled reflected step vector.
- `step_value`: The quadratic value at the reflected step.
- `step_quadratic`: The Hessian quadratic form at `step_hat`.
"""
function compute_reflected_step(
    x::AbstractVector{T},
    gn::AbstractVector{T},
    gn_hat::AbstractVector{T},
    ĝ::AbstractVector{T},
    Ĥ,
    D::AbstractVector{T},
    trust_radius::T,
    theta::T,
    LB::AbstractVector{T},
    UB::AbstractVector{T};
    Ĥgn_hat::AbstractVector{T}=Ĥ(gn_hat),
    quadratic_form=direction -> callable_hessian_quadratic_form(Ĥ, direction),
) where {T<:Real}
    # Compute step to boundary
    p_steplength, boundary_hit = stepsize_to_bound_feasible_region(x, gn, LB, UB)

    # Get the reflection direction. A broadcast rather than logical indexing, which on a GPU
    # materialises the index vector — one Int64 per entry — for the gather and the scatter.
    rf_hat = ifelse.(boundary_hit, -gn_hat, gn_hat)
    rf = D .* rf_hat

    # Boundary point and scaled step
    boundary_step = p_steplength * gn
    boundary_step_hat = p_steplength * gn_hat
    # Use a more conservative offset to avoid numerical issues
    safety_offset = sqrt(eps(T))
    x_boundary = @. x + (one(T) - safety_offset) * boundary_step  # Safely inside boundary

    # Compute limits for the reflection step
    _, to_trust = stepsizes_to_bound_trust_region(boundary_step_hat, rf_hat, trust_radius)
    to_feasible, hit_after_reflection = stepsize_to_bound_feasible_region(x_boundary, rf, LB, UB)
    release!(hit_after_reflection)
    release!(boundary_hit)
    release!(boundary_step)
    release!(x_boundary)
    release!(rf)

    # Find bounds on reflection step
    rf_steplength = min(to_trust, to_feasible)

    # Default to infinite value (will not be chosen), so the default vectors are never read
    # and need no copies of their own.
    rf_value = convert(T, Inf)
    rf_result = gn  # Default value
    rf_hat_result = gn_hat  # Default value
    gn_quadratic = gn_hat' * Ĥgn_hat
    rf_quadratic_result = gn_quadratic  # Matches the default step

    # Calculate reflection step if possible
    if rf_steplength > zero(T)
        # Lower bound: slightly back from boundary
        rf_steplength_l = (one(T) - theta) * p_steplength / rf_steplength

        # Upper bound: apply theta to limit search range when hitting feasible boundary
        if rf_steplength == to_feasible
            rf_steplength_u = theta * to_feasible
        else
            rf_steplength_u = to_trust
        end

        # Check if reflection range is valid
        if rf_steplength_l <= rf_steplength_u
            # Optimize along the reflected line. Only its scalar curvature needs a new
            # Hessian operation: the boundary point is a multiple of the Steihaug step, whose
            # full product is already available, and supplies the cross term by a dot product.
            rf_quadratic = quadratic_form(rf_hat)
            cross = p_steplength * (rf_hat' * Ĥgn_hat)
            boundary_quadratic = p_steplength^2 * gn_quadratic
            a = (1 // 2) * rf_quadratic
            b = ĝ' * rf_hat + cross
            c = ĝ' * boundary_step_hat + (1 // 2) * boundary_quadratic
            @debug "Computing reflection step by minimizing quadratic"
            optimal_t, rf_value = minimize_quadratic_1d(a, b, rf_steplength_l, rf_steplength_u, c)

            # Compute resulting step vectors
            rf_hat_result = @. boundary_step_hat + optimal_t * rf_hat
            rf_result = D .* rf_hat_result
            rf_quadratic_result = boundary_quadratic + 2optimal_t * cross +
                optimal_t^2 * rf_quadratic
        end
    else
        @debug "Reflection step invalid: rf_steplength = $rf_steplength"
    end
    release!(rf_hat)
    release!(boundary_step_hat)

    return rf_result, rf_hat_result, rf_value, rf_quadratic_result
end

"""
    compute_interior_newton_step(x, gn, gn_hat, ĝ, Ĥ, D, theta, LB, UB)

Compute a scaled Newton step that ensures strict interior feasibility.
First scales the Newton direction to reach the boundary of the feasible region,
then scales back by theta to stay strictly inside.

# Arguments
- `x`: Current point.
- `gn`: Original Inexact Newton direction.
- `gn_hat`: Scaled Inexact Newton direction.
- `ĝ`: Scaled gradient vector.
- `Ĥ`: Scaled Hessian function.
- `D`: Scaling vector.
- `theta`: Safety factor for feasibility (< 1).
- `LB`: Lower bounds for variables.
- `UB`: Upper bounds for variables.

# Returns
- `step`: The interior Newton step.
- `step_hat`: The scaled interior Newton step.
- `step_value`: The quadratic value at the interior Newton step.
- `step_quadratic`: The Hessian quadratic form at `step_hat`.
"""
function compute_interior_newton_step(
    x::AbstractVector{T},
    gn::AbstractVector{T},
    gn_hat::AbstractVector{T},
    ĝ::AbstractVector{T},
    Ĥ,
    D::AbstractVector{T},
    theta::T,
    LB::AbstractVector{T},
    UB::AbstractVector{T};
    Ĥgn_hat::AbstractVector{T}=Ĥ(gn_hat),
    p_steplength::T=first(stepsize_to_bound_feasible_region(x, gn, LB, UB)),
) where {T<:Real}
    # `p_steplength` is the step to the boundary along `gn`; the reflected step computes
    # the same one, so `choose_step` passes it along rather than paying for it twice.

    # Scale the Newton direction to reach the boundary, then apply theta to stay strictly
    # inside the feasible region — one scaling of each vector.
    scale = theta * p_steplength
    step = scale * gn
    step_hat = scale * gn_hat
    step_quadratic = scale^2 * (gn_hat' * Ĥgn_hat)

    @debug "Computing interior Newton step value (from boundary step scaled by theta)"
    step_value = ĝ' * step_hat + (1 // 2) * step_quadratic

    return step, step_hat, step_value, step_quadratic
end

"""
    compute_steepest_descent_step(x, ĝ, D, trust_radius, theta, LB, UB)

Compute the steepest descent step.

# Arguments
- `x`: The current point.
- `ĝ`: The scaled gradient vector.
- `Ĥ`: The scaled Hessian function.
- `D`: The scaling vector.
- `trust_radius`: The trust region radius.
- `theta`: Safety factor for feasibility (< 1).
- `LB`: Lower bounds for variables.
- `UB`: Upper bounds for variables.

# Returns
- `step`: The steepest descent step.
- `step_hat`: The scaled steepest descent step.
- `step_value`: The quadratic value at the steepest descent step.
- `step_quadratic`: The Hessian quadratic form at `step_hat`.
"""
function compute_steepest_descent_step(
    x::AbstractVector{T},
    ĝ::AbstractVector{T},
    Ĥ,
    D::AbstractVector{T},
    trust_radius::T,
    theta::T,
    LB::AbstractVector{T},
    UB::AbstractVector{T};
    quadratic_form=direction -> callable_hessian_quadratic_form(Ĥ, direction),
) where {T<:Real}
    # Steepest descent direction
    sd_hat = -ĝ
    sd_dir = D .* sd_hat

    # Calculate step limits
    sd_hat_norm = norm(sd_hat)
    to_trust = sd_hat_norm > 0 ? trust_radius / sd_hat_norm : convert(T, Inf)
    to_feasible, hit = stepsize_to_bound_feasible_region(x, sd_dir, LB, UB)
    release!(hit)
    release!(sd_dir)

    # Determine maximum step length
    if to_feasible < to_trust
        sd_steplength_max = theta * to_feasible  # Apply theta to limit search range
    else
        sd_steplength_max = to_trust  # Limited by trust region
    end

    # Optimize along steepest descent direction. The line starts at the origin, so the
    # quadratic has no constant or cross term and needs only the one product.
    sd_quadratic = quadratic_form(sd_hat)
    a = (1 // 2) * sd_quadratic
    b = ĝ' * sd_hat
    @debug "Computing steepest descent step by minimizing quadratic"
    optimal_t, step_value = minimize_quadratic_1d(a, b, zero(T), sd_steplength_max, zero(T))

    # Compute resulting step vectors
    step_hat = optimal_t * sd_hat
    step = D .* step_hat
    step_quadratic = optimal_t^2 * sd_quadratic
    release!(sd_hat)

    return step, step_hat, step_value, step_quadratic
end

"""
    choose_step(x, Ĥ, ĝ, gn, gn_hat, D, trust_radius, theta, LB, UB)

Choose the best step from three potential steps: Inexact Newton, Reflected Inexact Newton, or Steepest Descent.
Selects the step that minimizes the quadratic approximation while respecting trust region and feasibility constraints.

# Arguments
- `x`: The current point.
- `Ĥ`: The scaled Hessian function.
- `ĝ`: The scaled gradient vector.
- `gn`: The Inexact Newton direction.
- `gn_hat`: The scaled Inexact Newton direction.
- `D`: The scaling vector.
- `trust_radius`: The trust region radius.
- `theta`: Safety factor for feasibility (< 1).
- `LB`: Lower bounds for variables.
- `UB`: Upper bounds for variables.

# Returns
- `step`: The chosen step.
- `step_hat`: The chosen step in the scaled space.
- `step_value`: The value of the quadratic approximation at the chosen step.
- `step_quadratic`: The Hessian quadratic form at the chosen step.
- `newton_quadratic`: The Hessian quadratic form at the input Steihaug step.
"""
function choose_step(
    x::AbstractVector{T},
    Ĥ,
    ĝ::AbstractVector{T},
    gn::AbstractVector{T},
    gn_hat::AbstractVector{T},
    D::AbstractVector{T},
    trust_radius::T,
    theta::T,
    LB::AbstractVector{T},
    UB::AbstractVector{T};
    Ĥgn_hat::AbstractVector{T}=Ĥ(gn_hat),
    quadratic_form=direction -> callable_hessian_quadratic_form(Ĥ, direction),
    projected_newton_step::Bool=false,
) where {T<:Real}
    # First check if the full Newton step is feasible
    newton_feasible, newton_step, newton_step_hat, newton_value, gn_quadratic =
        compute_newton_step(x, gn, gn_hat, ĝ, Ĥ, LB, UB; H_hat_gn_hat=Ĥgn_hat)

    if newton_feasible
        @debug "Choosing full Inexact Newton step"
        return newton_step, newton_step_hat, newton_value, gn_quadratic, gn_quadratic
    end
    # The infeasible placeholders are three fresh zero vectors that nothing reads.
    release!(newton_step)
    release!(newton_step_hat)

    # Compute the three candidate steps. Every candidate is scored with the quadratic model,
    # and the Newton direction enters all of them, so its product is taken once here and
    # shared; the reflected and steepest descent directions each add one more.
    @debug "Computing candidate steps"

    # 1. Reflected Newton step
    rf_step, rf_step_hat, rf_value, rf_quadratic = compute_reflected_step(
        x, gn, gn_hat, ĝ, Ĥ, D, trust_radius, theta, LB, UB;
        Ĥgn_hat, quadratic_form)

    # 2. Interior Newton step - Fixed: now passing all required arguments
    p_steplength, hit = stepsize_to_bound_feasible_region(x, gn, LB, UB)
    release!(hit)
    gn_step, gn_step_hat, gn_value, gn_step_quadratic = compute_interior_newton_step(
        x, gn, gn_hat, ĝ, Ĥ, D, theta, LB, UB; Ĥgn_hat, p_steplength)

    # 3. Steepest descent step
    sd_step, sd_step_hat, sd_value, sd_quadratic = compute_steepest_descent_step(
        x, ĝ, Ĥ, D, trust_radius, theta, LB, UB; quadratic_form)

    # 4. Projected Newton step, only when asked for: see `compute_projected_newton_step`.
    pj_step, pj_step_hat, pj_value, pj_quadratic = if projected_newton_step
        compute_projected_newton_step(x, gn, gn_hat, ĝ, theta, LB, UB; quadratic_form)
    else
        gn, gn_hat, convert(T, Inf), gn_quadratic
    end

    # Select the step with the minimum value
    step_values = [gn_value, rf_value, sd_value, pj_value]
    min_value, idx = findmin(step_values)

    @debug "Step values - Newton: $(gn_value), Reflected: $(rf_value), Steepest Descent: $(sd_value), Projected: $(pj_value)"

    # The candidates not taken are garbage from here on. The reflected step's vectors
    # may still be the inputs themselves (its defaults), which the caller keeps.
    candidates = ((gn_step, gn_step_hat), (rf_step, rf_step_hat), (sd_step, sd_step_hat),
        (pj_step, pj_step_hat))
    for (k, candidate) in enumerate(candidates), vector in candidate
        k == idx && continue
        vector === gn || vector === gn_hat || release!(vector)
    end

    if idx == 1
        @debug "Choosing scaled Inexact Newton step"
        return gn_step, gn_step_hat, gn_value, gn_step_quadratic, gn_quadratic
    elseif idx == 2
        @debug "Choosing Reflected Inexact Newton step"
        return rf_step, rf_step_hat, rf_value, rf_quadratic, gn_quadratic
    elseif idx == 3
        @debug "Choosing Steepest Descent step"
        return sd_step, sd_step_hat, sd_value, sd_quadratic, gn_quadratic
    else
        @debug "Choosing Projected Inexact Newton step"
        return pj_step, pj_step_hat, pj_value, pj_quadratic, gn_quadratic
    end
end

"""
    compute_projected_newton_step(x, gn, gn_hat, ĝ, theta, LB, UB; quadratic_form)

Cut back only the components of the inexact Newton step that would leave the box, to `theta`
times their distance to the bound, and keep everyone else's full step.

The interior Newton candidate scales the *whole* step by the distance to the bound of its
single worst component, so with many bounded unknowns one unidentifiable one — a voxel with
no signal whose T₁ wants to move by five log-units — shrinks the step of every well-determined
unknown by the same factor, the model ratio is rated against the unshortened Steihaug step,
and the trust radius collapses while the bulk of the solution barely moves. Clamping per
component keeps the step inside the box and inside the trust region (every scaled component
is no longer than the Steihaug one), at the cost of one quadratic form for its model value.
Nothing lands exactly on a bound: `theta < 1` keeps the point strictly interior, as the other
candidates do.
"""
function compute_projected_newton_step(
    x::AbstractVector{T},
    gn::AbstractVector{T},
    gn_hat::AbstractVector{T},
    ĝ::AbstractVector{T},
    theta::T,
    LB::AbstractVector{T},
    UB::AbstractVector{T};
    quadratic_form,
) where {T<:Real}
    # `LB - x ≤ 0 ≤ UB - x` at an interior point, so the clamp only ever shortens a component;
    # an infinite bound leaves its side untouched.
    step = @. clamp(gn, theta * (LB - x), theta * (UB - x))
    # Shorten the scaled step by the same per-component factor rather than dividing by `D`,
    # which is zero for a component sitting on its bound (where `gn` is zero as well).
    step_hat = @. ifelse(gn == 0, zero(T), step / gn * gn_hat)
    step_quadratic = quadratic_form(step_hat)
    step_value = ĝ' * step_hat + (1 // 2) * step_quadratic
    return step, step_hat, step_value, step_quadratic
end

"""
    function _calculate_ratio(actual_reduction, g, H, s, ŝ, C, modified_reduction_for_ratio, to)

Calculate the ratio of actual to predicted reduction in the cost function.
The ratio is calculated as the actual reduction divided by the predicted reduction. The predicted reduction is computed using the quadratic approximation of the cost function.
The actual reduction is modified by subtracting the quadratic term of the predicted reduction if `modified_reduction_for_ratio` is true.

# Arguments
- `actual_reduction::T`: The actual reduction in the cost function.
- `g::AbstractVector{T}`: The gradient vector.
- `H::Function`: The Hessian operator.
- `s::AbstractVector{T}`: The step vector.
- `ŝ::AbstractVector{T}`: The scaled step vector.
- `C::AbstractVector{T}`: The scaling vector.
- `modified_reduction_for_ratio::Bool`: A flag indicating whether to modify the actual reduction for the ratio calculation.
- `to::TimerOutputs.TimerOutput`: The timer output object for logging.

# Returns
`ratio::T`: The ratio of actual to predicted reduction.
"""
function _calculate_ratio(actual_reduction, g, H, s, ŝ, C, modified_reduction_for_ratio, to;
    sHs=nothing)

    # `sHs = s' * H * s` when the caller already has the product from the step selection.
    @timeit to "Predict reduction" predicted_reduction =
        -((g' * s) + (1 // 2) * (sHs === nothing ? s' * (H * s) : sHs))

    if modified_reduction_for_ratio
        @timeit to "Modify reduction" modified_reduction = actual_reduction - ((1 // 2) * ŝ' * (C .* ŝ))
        numerator = modified_reduction
    else
        numerator = actual_reduction
    end

    # Guard against 0/0 which produces NaN. When both numerator and predicted
    # reduction are zero the step made no change — treat as perfect agreement.
    if predicted_reduction == 0 && numerator == 0
        ratio = one(eltype(s))
    else
        ratio = numerator / predicted_reduction
    end

    return ratio
end
