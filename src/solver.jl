function trust_region_reflective(
    objective::Function,
    x0::AbstractVector{T},
    LB::AbstractVector{T},
    UB::AbstractVector{T},
    callback::Function,
    to::TimerOutputs.TimerOutput,
    options::TRFOptions = TRFOptions{T}(),
    ) where T<:Real

    # Load the initial guess
    x = x0

    @info "    Calling f,r,g,H, H⁻¹_approx = objective(x,'frgH')"
    @timeit to "frgH" f, r, g, H, H⁻¹_approx = objective(x, "frgH")

    if f == zero(T)
        @info "    f == 0 at initial point; returning x0 unchanged"
        return x0
    end

    # Set initial trust radius
    Δ = norm(x)
    if Δ == zero(T)
        # When x0 is all zeros, use a default value based on problem dimensions
        Δ = one(T) * sqrt(length(x))
    end

    # Set initial trust radius with the guaranteed non-zero norm
    Δ = options.init_scale_radius * Δ |> eltype(x)
    Δ_limit = Δ * 1E-10 |> eltype(x)
    if options.initial_radius > 0
        Δ = options.initial_radius |> eltype(x)
    end

    iter = 1
    converged = false

    t = 0.0 |> eltype(x)

    @info "Initialize solver state"

    @timeit to "Initialize state" state = SolverState(x, f, r, t)

    while ((iter < (options.max_iter_trf + 1)) && (!converged))

        # We determine two scaling factors: one from the diagonal of JᴴJ. This one makes parameters with low curvature move faster.
        # The other is related to the distance of parameters to their respective boundaries.
        # It slows down parameters that are close to their boundaries.

        @info "ITERATION #$(iter)"

        if iter > 1
            @info "    Calling f,r,g,H, H⁻¹_approx = objective(x,'frgH')"
            @timeit to "Objective (frgH)" f, r, g, H, H⁻¹_approx = objective(x, "frgH")
        end

        @info "    f: $(f)"
        @info "    Δ: $(Δ)"

        @timeit to "CL scaling" v, dv = coleman_li_scaling_factors(x, g, LB, UB)

        # Check for convergence using the scaled gradient norm (matching scipy).
        # The Coleman-Li scaling v zeros out gradient components at active bounds,
        # correctly detecting convergence at constrained optima.
        g_norm = norm(v .* g, Inf)
        tol = options.tol_convergence

        if g_norm < tol
            @info "Convergence achieved: scaled gradient norm $(g_norm) below tolerance $(tol)"
            converged = true
            break
        end




        # Make scaling operator and scale gradient and Hessian
        @timeit to "D" D = sqrt.(v)
        @timeit to "ĝ" ĝ = D .* g
        @timeit to "C" C = dv .* g
        # Always include the Coleman-Li derivative term (C .* x) in the scaled Hessian,
        # as it regularizes the quadratic model to account for the nonlinear scaling.
        H_scaled = function (x)
            Dx = D .* x
            Hx = H * Dx
            Hx === Dx || release!(Dx)
            # One fused broadcast for the scaling and the Coleman-Li term: at 2.5 × 10^7
            # unknowns each temporary is 100 MB, and this runs on every Hessian product.
            scaled = @. D * Hx + C * x
            release!(Hx)
            return scaled
        end
        H_scaled_quadratic = function (direction)
            physical_direction = D .* direction
            value = hessian_quadratic_form(H, physical_direction)
            release!(physical_direction)
            correction = C .* direction
            value += direction' * correction
            release!(correction)
            return value
        end
        P = build_steihaug_preconditioner(H⁻¹_approx, D)

        step_accepted = false
        perform_steihaug = true
        sh_iter = -1

        # Initialise with a concrete type to avoid Union{Nothing, Vector{...}} inference
        # inside the inner loop. The type matches the return value of steihaug_store_steps.
        steps = Vector{typeof(ĝ)}()
        step_norms = Vector{eltype(ĝ)}()
        Ĥŝ = ĝ

        while !step_accepted

            # Compute potential step using Steihaug
            z0 = zero(ĝ)
            if perform_steihaug

                @timeit to "Steihaug" steps, step_norms, Ĥŝ = steihaug_store_steps_with_hessian(
                    H_scaled, ĝ, Δ, P, options.max_iter_steihaug,
                    options.tol_steihaug, z0)
                ŝ = steps[end]
            else
                ŝ = steps[sh_iter]
                Ĥŝ = H_scaled(ŝ)
            end

            s = D .* ŝ
            # Select best step taking into account feasible region
            # Guard against NaN: if v.*g contains NaN, norm returns NaN and
            # max(0.995, NaN) returns NaN in Julia, poisoning all downstream steps.
            vg_norm = norm(v .* g, Inf)
            theta = (isnan(vg_norm) ? 0.995 : max(0.995, 1 - vg_norm)) |> eltype(x)
            @info "Choose step"

            # Steihaug accumulates the scaled Hessian product alongside its final iterate.
            # Candidate selection uses that product for the Newton/reflection cross term and
            # asks the Hessian only for scalar quadratic forms of the other directions.
            @timeit to "Choose step" step, step_hat, step_value, step_quadratic,
                steihaug_quadratic = choose_step(
                    x, H_scaled, ĝ, s, ŝ, D, Δ, theta, LB, UB;
                    Ĥgn_hat=Ĥŝ, quadratic_form=H_scaled_quadratic,
                    projected_newton_step=options.projected_newton_step)
            Ĥŝ === ŝ || release!(Ĥŝ)
            @timeit to "x_new" x_new = clamp.(x + step, LB, UB)

            # Once the proposed update rounds to the current parameters, reducing the
            # radius cannot resolve it. Stop before evaluating the same expensive model
            # repeatedly, without reporting an unaccepted step to the callback.
            if all(x_new .== x)
                @info "Stopping: the proposed update is below parameter precision"
                converged = true
                break
            end

            # Compute new objective
            @info "    Calling f,r = objective(x_new,'fr')"
            @timeit to "Objective (fr)" f_new, r_new = objective(x_new, "fr")

            # Compute actual reduction and modification based on the scaling
            actual_reduction = f - f_new

            # Calculate ratio of actual to predicted reduction
            # The step the model is held to account for: the one actually taken, or — the
            # historical default — the Steihaug step it was derived from, which predicts more
            # than a reflected or shortened step can deliver. See `ratio_for_chosen_step`.
            rated, rated_hat, rated_quadratic = options.ratio_for_chosen_step ?
                (step, step_hat, step_quadratic) : (s, ŝ, steihaug_quadratic)
            correction = C .* rated_hat
            sHs = rated_quadratic - rated_hat' * correction
            release!(correction)
            ratio = _calculate_ratio(actual_reduction, g, H, rated, rated_hat, C, options.modified_reduction_for_ratio, to; sHs)

            # Determine whether to accept the step
            # Guard: never accept a step that produced NaN in the objective,
            # even if Δ < Δ_limit (the force-accept safety net).
            step_has_nan = isnan(f_new) || any(isnan, x_new)
            if !step_has_nan && ((actual_reduction > 0 && ratio > 0.1) || Δ < Δ_limit)
                @info "    Step accepted"
                step_accepted = true

                @timeit to "Adjust Δ" Δ = adjust_trust_radius(ratio, rated_hat, Δ)

                x = x_new
                f = f_new
                r = r_new

                @timeit to "Update state" begin
                    state.x = hcat(state.x, x)
                    state.f = vcat(state.f, f)
                    state.r = hcat(state.r, r)
                    state.t = vcat(state.t, t)
                    state.Δ = Δ
                end

                perform_steihaug = true
            else
                @info "    Find a smaller step (reduction: $(actual_reduction)"

                sh_iter = length(steps)

                while sh_iter >= length(steps)
                    Δ = Δ / 2
                    @info "   Trust radius reduced to: $(Δ)"
                    @timeit to "Find smaller step" sh_iter = findlast(step_norms .<= Δ)

                    if sh_iter === nothing
                        sh_iter = 1
                        break
                    end

                end
                if sh_iter == 1
                    perform_steihaug = true
                else
                    perform_steihaug = false
                end
            end
        end # Step accepted

        converged && break
        callback(iter, state)

        iter += 1

    end

    return state.x[:, end]
end
