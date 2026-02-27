"""
Particle filters which approximate the score and fisher information.
"""

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import jax.tree_util as jtu
from jax import lax, random

import pfjax.utils as utils
from pfjax.particle_resamplers import resample_multinomial


def particle_filter(
    model,
    key,
    y_meas,
    theta,
    n_particles,
    resampler=resample_multinomial,
    score=False,
    fisher=False,
    history=False,
    stop_gradient=False,
):
    r"""
    Basic particle filter.

    **Notes:**

    - Can optionally use an auxiliary particle filter if `model.pf_aux()` is provided.

    - The score and fisher information are estimated using the method described
      by Poyiadjis et al 2011, Algorithm 1.

    - Should have the option of adding new measurements as we go along.  So for
      example, could have an argument `init=None`, which if not `None` is the
      carry from `lax.scan()`.  Should then also return the carry as an output...

    Args:
        model: Object specifying the state-space model having the following methods:

            - `pf_init : (key, y_init, theta) -> (x_particles, logw)`: For sampling and calculating log-weights for the initial latent variable.

            - `pf_step : (key, x_prev, y_curr, theta) -> (x_particles, logw)`: For sampling and calculating log-weights for each subsequent latent variable.

            - `pf_aux : (x_prev, y_curr, theta) -> logw`: Optional method providing look-forward log-weights of the auxillary particle filter.

            - `state_lpdf : (x_curr, x_prev, theta) -> lpdf`: Optional method specifying the log-density of the state model.  Only required if `score or fisher == True`.

            - `meas_lpdf : (y_curr, x_curr, theta) -> lpdf`: Optional method specifying the log-density of the measurement model.  Only required if `score or fisher == True`.

        key: PRNG key.
        y_meas: JAX array with leading dimension `n_obs` containing the measurement variables `y_meas = (y_0, ..., y_T)`, where `T = n_obs-1`.
        theta: Parameter value.
        n_particles: Number of particles.
        resampler: Function used at step `t` to obtain sample of particles from `p(x_{t} | y_{0:t}, theta)` out of a sample of particles from `p(x_{t-1} | y_{0:t-1}, theta)`.   The argument signature is `resampler(x_particles, logw, key)`, and the return value is a dictionary with mandatory element `x_particles`  and optional elements that get carried to the next step `t+1` via `lax.scan()`.
        score: Whether or not to return an estimate of the score function at `theta`.  Only works if `resampler` has an output element named `ancestors`.
        fisher: Whether or not to return an estimate of the Fisher information at `theta`.  Only works if `resampler` has an output element named `ancestors`.  If `True` returns score as well.
        history: Whether to output the history of the filter or only the last step.
        stop_gradient: If `True`, applies the stop-gradient resampling trick for autodiff (forward pass unchanged). Requires `resampler` to return `ancestors`.

    Returns:
        Dictionary:

        - **x_particles** - JAX array containing the state variable particles at the last time point (leading dimension `n_particles`) or at all time points (leading dimensions `(n_obs, n_particles)` if `history=True`.
        - **logw** - JAX array containing unnormalized log weights at the last time point (dimensions `n_particles`) or at all time points (dimensions (n_obs, n_particles)`) if `history=True`.
        - **loglik** - The particle filter loglikelihood evaluated at `theta`.
        - **score** - Optional 1D JAX array of size `n_theta = length(theta)` containing the estimated score at `theta`.
        - **fisher** - Optional JAX array of shape `(n_theta, n_theta)` containing the estimated observed fisher information at `theta`.
        - **resample_out** - If `history=True`, a dictionary of additional outputs from `resampler` function.  The leading dimension of each element of the dictionary has leading dimension `n_obs-1`, since these additional outputs do not apply to the first time point `t=0`.
    """
    n_obs = jtu.tree_leaves(y_meas)[0].shape[0]
    has_aux = callable(getattr(model, "pf_aux", None))
    has_acc = score or fisher

    # accumulator for derivatives
    def accumulate_deriv(x_prev, x_curr, y_curr, acc_prev):
        """
        Accumulate quantities for score and hessian computations.
        """
        grad_meas = jax.grad(model.meas_lpdf, argnums=2)
        grad_state = jax.grad(model.state_lpdf, argnums=2)
        alpha = (
            grad_meas(y_curr, x_curr, theta)
            + grad_state(x_curr, x_prev, theta)
            + acc_prev["alpha"]
        )
        acc_curr = {"alpha": alpha}
        if fisher:
            hess_meas = jax.jacfwd(jax.jacrev(model.meas_lpdf, argnums=2), argnums=2)
            hess_state = jax.jacfwd(jax.jacrev(model.state_lpdf, argnums=2), argnums=2)
            beta = (
                hess_meas(y_curr, x_curr, theta)
                + hess_state(x_curr, x_prev, theta)
                + acc_prev["beta"]
            )
            acc_curr["beta"] = beta
        return acc_curr

    # internal functions for vmap
    def pf_step(key, x_prev, y_curr):
        # NOTE: do NOT detach theta for the proposal here; the DPF paper's
        # stop-gradient modification applies to resampling/mixing weights only.
        return model.pf_step(
            key=key,
            x_prev=x_prev,
            y_curr=y_curr,
            theta=theta,
        )

    def pf_init(key):
        # Similarly, keep theta intact for the initial draw.
        return model.pf_init(
            key=key,
            y_init=utils.tree_subset(y_meas, 0),
            theta=theta,
        )

    def pf_aux(x_prev, y_curr):
        if has_aux:
            logw_aux = model.pf_aux(x_prev=x_prev, y_curr=y_curr, theta=theta)
        else:
            logw_aux = jnp.array(0.0)
        return logw_aux

    # lax.scan stepping function
    def filter_step(carry, y_curr):
        # 1. sample particles from previous time point
        key, subkey = random.split(carry["key"])
        # auxiliary weights
        logw_aux = jax.vmap(
            fun=pf_aux,
            in_axes=(0, None),
        )(carry["x_particles"], y_curr)
        resample_logw = carry["logw"] + logw_aux
        # resampled particles
        resample_out = resampler(
            key=subkey,
            x_particles_prev=carry["x_particles"],
            logw=lax.stop_gradient(resample_logw) if stop_gradient else resample_logw,
        )
        if stop_gradient and ("ancestors" not in resample_out):
            raise ValueError(
                "stop_gradient=True for particle_filter requires resampler to return "
                "'ancestors' so the resampling correction can be applied."
            )
        # 2. sample particles for current time point
        key, *subkeys = random.split(key, num=n_particles + 1)
        x_particles, logw = jax.vmap(
            fun=pf_step,
            in_axes=(0, 0, None),
        )(jnp.array(subkeys), resample_out["x_particles"], y_curr)
        # correct logw
        logw_aux = jax.vmap(
            fun=pf_aux,
            in_axes=(0, None),
        )(x_particles, y_curr)
        logw = logw - logw_aux
        # stop-gradient correction term (no forward-pass effect)
        if stop_gradient:
            # Correction uses the normalized resampling probabilities.
            # Use the *same* resampling log-weights that were passed to the resampler
            # (i.e. resample_logw), normalize them, and compute the ancestor log-probs
            # for the drawn ancestors; then add (logp - stop_grad(logp)) to the
            # resulting weights so the forward pass is unchanged but AD receives the
            # desired surrogate gradients (DPF / Algorithm 1).
            logp_resample = resample_logw - jsp.special.logsumexp(resample_logw)
            logp_anc = logp_resample[resample_out["ancestors"]]
            logw = logw + (logp_anc - lax.stop_gradient(logp_anc))
        # 3. accumulate values for score and/or fisher information
        if has_acc:
            acc_prev = {"alpha": carry["alpha"]}
            if fisher:
                acc_prev["beta"] = carry["beta"]
            # resample acc_prev
            acc_prev = utils.tree_subset(
                tree=acc_prev,
                index=resample_out["ancestors"],
            )
            # add new values to get acc_curr
            acc_curr = jax.vmap(
                fun=accumulate_deriv,
                in_axes=(0, 0, None, 0),
            )(resample_out["x_particles"], x_particles, y_curr, acc_prev)
        # 4. compute carry and stack
        res_carry = {
            "x_particles": x_particles,
            "logw": logw,
            "key": key,
            "loglik": carry["loglik"] + jsp.special.logsumexp(logw),
        }
        if has_acc:
            res_carry.update(acc_curr)
        if history:
            res_stack = {k: res_carry[k] for k in ["x_particles", "logw"]}
            if set(["x_particles"]) < resample_out.keys():
                # include the other elements of resample_out
                res_stack["resample_out"] = utils.rm_keys(
                    x=resample_out, keys="x_particles"
                )
        else:
            res_stack = None
        return res_carry, res_stack

    # lax.scan initial value
    key, *subkeys = random.split(key, num=n_particles + 1)
    x_particles, logw = jax.vmap(pf_init)(jnp.array(subkeys))
    filter_init = {
        "x_particles": x_particles,
        "logw": logw,
        "loglik": jsp.special.logsumexp(logw),
        "key": key,
    }
    if has_acc:
        # dummy initialization for derivatives
        filter_init["alpha"] = jnp.zeros((n_particles, theta.size))
        if fisher:
            filter_init["beta"] = jnp.zeros((n_particles, theta.size, theta.size))

    # lax.scan itself
    last, full = lax.scan(
        f=filter_step,
        init=filter_init,
        xs=utils.tree_subset(y_meas, jnp.arange(1, n_obs)),
    )

    # format output
    if history:
        # append initial values of x_particles and logw
        full["x_particles"] = utils.tree_append_first(
            tree=full["x_particles"], first=filter_init["x_particles"]
        )
        full["logw"] = utils.tree_append_first(
            tree=full["logw"], first=filter_init["logw"]
        )
    else:
        full = last

    # calculate loglikelihood
    full["loglik"] = last["loglik"] - n_obs * jnp.log(n_particles)
    if has_acc:
        if not fisher:
            # calculate score only
            full["score"] = utils.tree_mean(last["alpha"], last["logw"])
        else:
            # calculate score and fisher information
            prob = utils.logw_to_prob(last["logw"])
            alpha = last["alpha"]
            beta = last["beta"]
            alpha, gamma = jax.vmap(lambda p, a, b: (p * a, p * (jnp.outer(a, a) + b)))(
                prob, alpha, beta
            )
            alpha = jnp.sum(alpha, axis=0)
            hess = jnp.sum(gamma, axis=0) - jnp.outer(alpha, alpha)
            full["score"] = alpha
            full["fisher"] = -hess

    return full


def particle_filter_rb(
    model,
    key,
    y_meas,
    theta,
    n_particles,
    resampler=resample_multinomial,
    score=False,
    fisher=False,
    history=False,
    stop_gradient=False,
    stop_proposal_gradient=True,
):
    r"""
    Marginal particle filter (PF2 / DPF2-style) function.

    Implements the Rao-Blackwellized / marginal particle filter forward pass
    and, when `stop_gradient=True`, applies the DPF2 modification:
    stop gradients through the *normalized* mixture component weights used in
    - sampling from the proposal mixture
    - the proposal-mixture denominator

    Optionally, `stop_proposal_gradient=True` applies the additional practical
    recommendation of stopping gradients through the proposal term throughout
    the program (useful e.g. bootstrap proposals).

    Parameters
    ----------
    model, key, y_meas, theta, n_particles : as in other functions
    resampler : resampler function
    score, fisher, history : booleans as before
    stop_gradient : If True, apply DPF2-style stop-grad on normalized mixture weights
    stop_proposal_gradient : If True, also stop gradients through proposal sampling/logpdf
                              (practical recommendation; not part of DPF2 itself)

    Returns
    -------
    dict:
        same structure as other filters: x_particles, logw_bar, loglik, score, fisher, etc.
    """
    model = model
    resampler = resampler
    stop_gradient = stop_gradient
    stop_proposal_gradient = stop_proposal_gradient

    n_obs = jtu.tree_leaves(y_meas)[0].shape[0]
    has_aux = callable(getattr(model, "pf_aux", None))
    has_acc = score or fisher

    def _theta_prop():
        return lax.stop_gradient(theta) if stop_proposal_gradient else theta

    def _maybe_detach_x(x):
        return lax.stop_gradient(x) if stop_proposal_gradient else x

    def accumulate_deriv(x_prev, x_curr, y_curr, acc_prev, logw_prop_prev):
        """
        Accumulator for weights and possibly derivative calculations.

        acc_prev : dict contains 'logw_bar' and optionally alpha/beta
        logw_prop_prev : proposal-side previous mixture log-weights already arranged
                         according to DPF2 normalization / detachment conventions.
        """
        logw_bar = acc_prev["logw_bar"]

        # Numerator terms (target mixture)
        logw_targ = (
            model.state_lpdf(x_curr=x_curr, x_prev=x_prev, theta=theta) + logw_bar
        )

        step_lpdf = model.step_lpdf(
            x_curr=x_curr,
            x_prev=x_prev,
            y_curr=y_curr,
            theta=_theta_prop(),
        )
        if stop_proposal_gradient:
            step_lpdf = lax.stop_gradient(step_lpdf)

        # Proposal-mixture denominator terms. In DPF2 mode, logw_prop_prev will
        # already contain the normalized/stop-grad form. Otherwise it is the
        # raw logw_prev + logw_aux.
        logw_prop = step_lpdf + logw_prop_prev

        acc_full = {"logw_targ": logw_targ, "logw_prop": logw_prop}
        if has_acc:
            grad_meas = jax.grad(model.meas_lpdf, argnums=2)
            grad_state = jax.grad(model.state_lpdf, argnums=2)
            alpha = (
                grad_meas(y_curr, x_curr, theta)
                + grad_state(x_curr, x_prev, theta)
                + acc_prev["alpha"]
            )
            acc_full["alpha"] = alpha
            if fisher:
                hess_meas = jax.jacfwd(
                    jax.jacrev(model.meas_lpdf, argnums=2), argnums=2
                )
                hess_state = jax.jacfwd(
                    jax.jacrev(model.state_lpdf, argnums=2), argnums=2
                )
                beta = (
                    jnp.outer(alpha, alpha)
                    + hess_meas(y_curr, x_curr, theta)
                    + hess_state(x_curr, x_prev, theta)
                    + acc_prev["beta"]
                )
                acc_full["beta"] = beta
        return acc_full

    def pf_step(key, x_prev, y_curr):
        """
        Sample from the proposal distribution q(x_t | x_{t-1}, y_t, theta).
        """
        x_curr = model.step_sample(
            key=key,
            x_prev=x_prev,
            y_curr=y_curr,
            theta=_theta_prop(),
        )
        return _maybe_detach_x(x_curr)

    def pf_init(key):
        return model.pf_init(
            key=key,
            y_init=utils.tree_subset(y_meas, 0),
            theta=theta,
        )

    def pf_aux(x_prev, y_curr):
        """
        Compute optional auxiliary mixture log-weights.

        If `model.pf_aux` is unavailable, defaults to zero.
        """
        if has_aux:
            logw_aux = model.pf_aux(
                x_prev=x_prev,
                y_curr=y_curr,
                theta=theta,
            )
        else:
            logw_aux = jnp.array(0.0)
        return logw_aux

    def pf_bar(x_prev, x_curr, y_curr, acc_prev, logw_prop_prev):
        """
        Update calculations relating to logw_bar.

        vmap over x_prev, loop over x_curr outside when called from filter_step.
        """
        acc_full = jax.vmap(
            accumulate_deriv,
            in_axes=(0, None, None, 0, 0),
        )(x_prev, x_curr, y_curr, acc_prev, logw_prop_prev)

        logw_targ, logw_prop = acc_full["logw_targ"], acc_full["logw_prop"]

        # Numerator (target mixture) term.
        logw_tilde = jsp.special.logsumexp(logw_targ) + model.meas_lpdf(
            y_curr=y_curr, x_curr=x_curr, theta=theta
        )
        # Marginal PF weight = target mixture / proposal mixture.
        logw_bar = logw_tilde - jsp.special.logsumexp(logw_prop)

        acc_curr = {"logw_bar": logw_bar}
        if has_acc:
            grad_curr = utils.tree_mean(
                tree=utils.rm_keys(acc_full, ["logw_targ", "logw_prop"]),
                logw=logw_targ,
            )
            if fisher:
                grad_curr["beta"] = grad_curr["beta"] - jnp.outer(
                    grad_curr["alpha"], grad_curr["alpha"]
                )
            acc_curr.update(grad_curr)
        return acc_curr

    # lax.scan stepping function
    def filter_step(carry, y_curr):
        # 1. sample particles from the proposal mixture
        key, subkey = random.split(carry["key"])

        # Optional auxiliary weights for APF-style mixture sampling extension.
        logw_aux = jax.vmap(
            pf_aux,
            in_axes=(0, None),
        )(carry["x_particles"], y_curr)

        # Previous filter weights (unnormalized and normalized)
        logw_prev = carry["logw_bar"]
        # normalized previous weights (log-probs)
        logw_prev_norm = logw_prev - jsp.special.logsumexp(logw_prev)

        # mixture log-weights for proposal sampling: normalized prev + aux
        # note: these are log-probabilities up to the normalization we compute next
        logw_mix = logw_prev_norm + logw_aux
        logw_mix_norm = logw_mix - jsp.special.logsumexp(logw_mix)

        # Sampling from proposal mixture (discrete component draw)
        if stop_gradient:
            # DPF2: pass normalized, stop-gradient mixture probabilities to resampler
            resample_logw_for_resampler = lax.stop_gradient(logw_mix_norm)
        else:
            # standard: pass raw unnormalized log-weights (prev + aux) for forward
            resample_logw_for_resampler = logw_prev + logw_aux

        resample_out = resampler(
            key=subkey,
            x_particles_prev=carry["x_particles"],
            logw=resample_logw_for_resampler,
        )

        key, *subkeys = random.split(key, num=n_particles + 1)
        x_particles = jax.vmap(
            pf_step,
            in_axes=(0, 0, None),
        )(jnp.array(subkeys), resample_out["x_particles"], y_curr)

        # 2. compute all O(N^2) mixture sums for marginal PF weights / RB stats
        if stop_gradient:
            # DPF2: use normalized/stop-grad previous weights in numerator representation,
            # and provide normalized stop-grad mixture log-weights to denominator terms.
            acc_prev = {"logw_bar": logw_prev_norm}
            logw_prop_prev = lax.stop_gradient(logw_mix_norm)
        else:
            # Preserve existing non-DPF behavior when stop_gradient=False.
            acc_prev = {"logw_bar": logw_prev}
            logw_prop_prev = logw_prev + logw_aux

        if has_acc:
            acc_prev["alpha"] = carry["alpha"]
            if fisher:
                acc_prev["beta"] = carry["beta"]

        acc_curr = jax.vmap(
            pf_bar,
            in_axes=(None, 0, None, None, None),
        )(carry["x_particles"], x_particles, y_curr, acc_prev, logw_prop_prev)

        if stop_gradient and has_aux:
            # Forward-pass invariance for APF-style extension:
            # switching to normalized numerator/denominator weights introduces a
            # constant shift (Lm - Lf) in logw_bar; remove it so stop-gradient
            # does not change forward values.
            lf = jsp.special.logsumexp(logw_prev)
            lm = jsp.special.logsumexp(logw_prev + logw_aux)
            acc_curr["logw_bar"] = acc_curr["logw_bar"] - (lm - lf)

        # 3. output
        res_carry = {
            "x_particles": x_particles,
            "loglik": carry["loglik"] + jsp.special.logsumexp(acc_curr["logw_bar"]),
            "key": key,
        }
        res_carry.update(acc_curr)

        if history:
            res_stack = {k: res_carry[k] for k in ["x_particles", "logw_bar"]}
            if set(["x_particles"]) < resample_out.keys():
                res_stack["resample_out"] = utils.rm_keys(
                    x=resample_out, keys="x_particles"
                )
        else:
            res_stack = None

        return res_carry, res_stack

    # lax.scan initial value
    key, *subkeys = random.split(key, num=n_particles + 1)
    x_particles, logw = jax.vmap(pf_init)(jnp.array(subkeys))
    filter_init = {
        "x_particles": x_particles,
        "loglik": jsp.special.logsumexp(logw),
        "logw_bar": logw,
        "key": key,
    }
    if has_acc:
        filter_init["alpha"] = jnp.zeros((n_particles, theta.size))
        if fisher:
            filter_init["beta"] = jnp.zeros((n_particles, theta.size, theta.size))

    # run scan
    last, full = lax.scan(
        f=filter_step,
        init=filter_init,
        xs=utils.tree_subset(y_meas, jnp.arange(1, n_obs)),
    )

    # format output
    if history:
        full["x_particles"] = utils.tree_append_first(
            tree=full["x_particles"], first=filter_init["x_particles"]
        )
        full["logw_bar"] = utils.tree_append_first(
            tree=full["logw_bar"], first=filter_init["logw_bar"]
        )
    else:
        full = last

    # log-likelihood
    full["loglik"] = last["loglik"] - n_obs * jnp.log(n_particles)

    if has_acc:
        if not fisher:
            full["score"] = utils.tree_mean(last["alpha"], last["logw_bar"])
        else:
            prob = utils.logw_to_prob(last["logw_bar"])
            alpha = last["alpha"]
            beta = last["beta"]
            alpha, gamma = jax.vmap(lambda p, a, b: (p * a, p * (jnp.outer(a, a) + b)))(
                prob, alpha, beta
            )
            alpha = jnp.sum(alpha, axis=0)
            hess = jnp.sum(gamma, axis=0) - jnp.outer(alpha, alpha)
            full["score"] = alpha
            full["fisher"] = -hess

    return full
