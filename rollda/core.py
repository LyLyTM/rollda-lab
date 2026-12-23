"""Exact rational census for rolling-window data assimilation on a small HMM.

Model (defined by this lab, not by any paper): a 4-state ring.  The base
dynamics stay put with probability 3/4 or advance one step with
probability 1/4; a mixing
parameter eps blends every row toward the uniform distribution,
``P_eps = (1-eps) P0 + eps * U``.  Observations are either

* ``parity``  -- y = x mod 2, flipped with probability q (many-to-one,
  nonlinear in the state), or
* ``alarm``   -- y = 1{x = 3}, flipped with probability q (rare event), or
* ``exact``   -- y = x with probability 1-q, else uniform over the rest.

Observations may be sparse (every k-th step).  We compare, exactly with
``Fraction`` arithmetic and a census over every observation sequence
weighted by its true probability under the model:

* full filtering posterior at time T (all observations),
* window posterior: restart from a chosen prior W steps before T and use
  only the observations inside the window (the rolling-window idealisation),
* editable history: the smoothed posterior of a past frame given later
  observations, versus the filter estimate made at that time and versus a
  window smoother that can only revise frames still inside the window.

Only the abstract of arXiv:2612.37501 was read; nothing here reproduces
that paper's method or experiments.
"""

from fractions import Fraction
from itertools import product

N = 4
F = Fraction


def transition(eps):
    """P_eps rows: (1-eps) * [stay 3/4, advance 1/4] + eps * uniform."""
    eps = F(eps)
    rows = []
    for x in range(N):
        row = [eps / N] * N
        row[x] += (1 - eps) * F(3, 4)
        row[(x + 1) % N] += (1 - eps) / 4
        rows.append(tuple(row))
    return tuple(rows)


def dobrushin(P):
    """Dobrushin contraction coefficient: max TV between two rows."""
    return max(tv(P[i], P[j]) for i in range(N) for j in range(N))


def emission(kind, q):
    """Return list over y of likelihood vectors L_y[x] = P(y | x)."""
    q = F(q)
    if kind == "parity":
        return tuple(
            tuple((1 - q) if (x % 2) == y else q for x in range(N))
            for y in range(2)
        )
    if kind == "alarm":
        return tuple(
            tuple((1 - q) if (x == 3) == bool(y) else q for x in range(N))
            for y in range(2)
        )
    if kind == "exact":
        return tuple(
            tuple((1 - q) if x == y else q / (N - 1) for x in range(N))
            for y in range(N)
        )
    raise ValueError(kind)


def tv(p, q):
    return sum(abs(a - b) for a, b in zip(p, q)) / 2


def normalise(v):
    s = sum(v)
    if s == 0:
        raise ValueError("zero-mass vector")
    return tuple(a / s for a in v), s


def predict(p, P):
    return tuple(sum(p[x] * P[x][z] for x in range(N)) for z in range(N))


def update(p, lik):
    return normalise(tuple(p[x] * lik[x] for x in range(N)))[0]


def observed_times(T, k):
    """Observations at times k, 2k, ... <= T (state index t = 0..T)."""
    return [t for t in range(1, T + 1) if t % k == 0]


def forward(P, emit, obs, prior, start=0):
    """Filtered posteriors for t = start..max(obs); obs maps t -> y.

    ``prior`` is the distribution of x_start before any observation at
    ``start``.  Returns dict t -> posterior of x_t given obs up to t.
    """
    end = max(obs) if obs else start
    p = tuple(prior)
    out = {}
    if start in obs:
        p = update(p, emit[obs[start]])
    out[start] = p
    for t in range(start + 1, end + 1):
        p = predict(p, P)
        if t in obs:
            p = update(p, emit[obs[t]])
        out[t] = p
    return out


def smooth(P, emit, obs, prior, start, end):
    """Smoothed posteriors P(x_t | obs in [start, end]) for t in range."""
    filt = forward(P, emit, {t: y for t, y in obs.items() if t <= end},
                   prior, start)
    # Backward messages beta_t[x] propto P(obs after t | x_t = x).
    beta = {end: tuple(F(1) for _ in range(N))}
    for t in range(end - 1, start - 1, -1):
        nxt = beta[t + 1]
        if t + 1 in obs:
            lik = emit[obs[t + 1]]
            nxt = tuple(nxt[z] * lik[z] for z in range(N))
        beta[t] = tuple(sum(P[x][z] * nxt[z] for z in range(N))
                        for x in range(N))
    return {t: normalise(tuple(filt[t][x] * beta[t][x]
                                for x in range(N)))[0]
            for t in range(start, end + 1)}


def sequence_weight(P, emit, obs, prior):
    """P(observation sequence) under the model, exact."""
    p = tuple(prior)
    w = F(1)
    end = max(obs) if obs else 0
    if 0 in obs:
        p, s = normalise(tuple(p[x] * emit[obs[0]][x] for x in range(N)))
        w *= s
    for t in range(1, end + 1):
        p = predict(p, P)
        if t in obs:
            p, s = normalise(tuple(p[x] * emit[obs[t]][x]
                                    for x in range(N)))
            w *= s
    return w


def census(T, k, kind, q):
    """Yield (obs dict, exact weight) for every observation sequence."""
    times = observed_times(T, k)
    emit = emission(kind, q)
    return times, emit


def uniform_prior():
    return tuple(F(1, N) for _ in range(N))


def peaked_prior(state, mass):
    rest = (1 - F(mass)) / (N - 1)
    return tuple(F(mass) if x == state else rest for x in range(N))


def window_tv_all(eps, T, Ws, k=1, kind="parity", q=F(1, 10),
                  restart_prior=None):
    """{W: (expected TV, max TV)} window vs full filtering at time T.

    One census over the observation-prefix tree: sequences sharing a
    prefix share the filter computations, and every window length is
    tracked simultaneously.  Weights are exact sequence probabilities.
    """
    P = transition(eps)
    emit = emission(kind, q)
    prior = uniform_prior()
    restart = restart_prior or prior
    starts = {W: T - W for W in Ws}
    exp_tv = {W: F(0) for W in Ws}
    max_tv = {W: F(0) for W in Ws}

    def rec(t, full, wins, w):
        # full/wins are posteriors of x_t; wins[W] is None before restart.
        if t == T:
            for W in Ws:
                d = tv(full, wins[W])
                exp_tv[W] += w * d
                if d > max_tv[W]:
                    max_tv[W] = d
            return
        full_next = predict(full, P)
        wins_next = {}
        for W in Ws:
            if wins[W] is not None:
                wins_next[W] = predict(wins[W], P)
            elif t + 1 == starts[W]:
                wins_next[W] = restart
            elif t + 1 > starts[W]:
                wins_next[W] = predict(restart, P)
            else:
                wins_next[W] = None
        if (t + 1) % k == 0:
            for y in range(len(emit)):
                lik = emit[y]
                full_y, s = normalise(tuple(full_next[x] * lik[x]
                                            for x in range(N)))
                wins_y = {W: (update(wins_next[W], lik)
                              if wins_next[W] is not None
                              and t + 1 > starts[W] else wins_next[W])
                          for W in Ws}
                rec(t + 1, full_y, wins_y, w * s)
        else:
            rec(t + 1, full_next, wins_next, w)

    rec(0, prior, {W: (restart if starts[W] == 0 else None) for W in Ws},
        F(1))
    return {W: (exp_tv[W], max_tv[W]) for W in Ws}


def window_tv_stats(eps, T, W, k=1, kind="parity", q=F(1, 10),
                    restart_prior=None):
    return window_tv_all(eps, T, [W], k, kind, q, restart_prior)[W]


def _propagate(p, P, steps):
    for _ in range(steps):
        p = predict(p, P)
    return p


def revision_stats(eps, T, lag, k=1, kind="parity", q=F(1, 10)):
    """Editable-history census for the frame at t = T - lag.

    Returns dict with exact expectations over observation sequences of:
    revision TV between filter-at-t and smoother-given-all-obs,
    true-state posterior mass of filter and of smoother (expected mass on
    the realised state, computed via the joint census over state paths is
    avoided: E[posterior(x_t)] under the joint equals sum_x E[post(x)^2]
    weighted by sequence probability -- the standard identity), and MAP
    accuracy of filter and smoother (same identity with argmax ties split
    evenly is *not* exact, so ties are broken by lowest index and the
    identity E[1{argmax = x_t}] = sum over sequences of w * post(argmax)
    is used, which is exact for any deterministic estimator).
    """
    P = transition(eps)
    times, emit = census(T, k, kind, q)
    prior = uniform_prior()
    t = T - lag
    acc = {name: F(0) for name in
           ("rev_tv", "mass_filt", "mass_smooth", "map_filt", "map_smooth")}
    for ys in product(range(len(emit)), repeat=len(times)):
        obs = dict(zip(times, ys))
        w = sequence_weight(P, emit, obs, prior)
        filt = forward(P, emit, obs, prior)[t]
        sm = smooth(P, emit, obs, prior, 0, T)[t]
        acc["rev_tv"] += w * tv(filt, sm)
        acc["mass_filt"] += w * sum(a * a for a in filt)
        acc["mass_smooth"] += w * sum(a * a for a in sm)
        acc["map_filt"] += w * filt[max(range(N), key=lambda x: filt[x])]
        acc["map_smooth"] += w * sm[max(range(N), key=lambda x: sm[x])]
    return acc


def window_smooth_tv(eps, T, W, lag, k=1, kind="parity", q=F(1, 10)):
    """TV between full smoother and window smoother for frame T-lag.

    The window smoother restarts uniform at T-W; if lag > W the frame has
    left the window and can no longer be revised, so it keeps its
    filter-at-t estimate.  Returns expected TV to the full smoother.
    """
    P = transition(eps)
    times, emit = census(T, k, kind, q)
    prior = uniform_prior()
    t = T - lag
    start = T - W
    exp_tv = F(0)
    for ys in product(range(len(emit)), repeat=len(times)):
        obs = dict(zip(times, ys))
        w = sequence_weight(P, emit, obs, prior)
        full_sm = smooth(P, emit, obs, prior, 0, T)[t]
        if lag <= W:
            win_obs = {tt: y for tt, y in obs.items() if tt > start}
            est = smooth(P, emit, win_obs, prior, start, T)[t]
        else:
            est = forward(P, emit, obs, prior)[t]
        exp_tv += w * tv(full_sm, est)
    return exp_tv
