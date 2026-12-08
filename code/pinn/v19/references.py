"""Generate independent switched-humidity cases and a finite-volume comparator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from v15.graded_physics import C_REF, H_M, H_T, KAPPA, LATENT, RHO_D0, grid, properties


END = 18.0
CUTOFF = 6.0
MASS_TIMES = np.arange(.5, 6.01, .5)
TEMP_TIMES = np.arange(1., 6.01, 1.)
SCORING_TIMES = np.array([3.25, 3.5, 6., 12., 18.])
SIGMA = np.array([.005, .10])
SEEDS = (8101, 8102, 8103)
BETA_STARTS = np.array([[0., 0.], [.20, -.20], [-.20, .20]])


def write_json(path, record):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def config(index, split):
    seed = {"dev": 18119000, "test": 28119000}[split] + index
    rng = np.random.default_rng(seed)
    temp0 = rng.uniform(20, 30)
    moisture0 = rng.uniform(2.2, 2.8)
    air = rng.uniform(45, 60)
    radius_ref = rng.uniform(.018, .022)
    beta = rng.uniform(-.35, .35, 2)
    low, high = rng.uniform(.035, .065), rng.uniform(.10, .14)
    source = dict(T0=temp0, C0=moisture0, Ta=air, Rref=radius_ref, switch=3., eq=[high, low])
    # A new batch of the same material at the same air temperature and velocity.
    # No transfer-batch measurements are made public to the inverse solver.
    transfer = dict(T0=rng.uniform(20, 30), C0=rng.uniform(2.2, 2.8),
                    Ta=air, Rref=radius_ref, switch=rng.uniform(1.5, 2.5),
                    eq=[rng.uniform(.145, .175), rng.uniform(.065, .090)])
    return seed, source, transfer, beta


def simulate(case, beta, times, n, start_state=None, start_time=0.0):
    """Restart BDF exactly at humidity switches; dense Jacobian via vectorized RHS."""
    x, faces, weight = grid(n)
    spacing = np.diff(x)[:, None]
    volumes = weight[:, None]
    face_radii = faces[:, None]
    rref = case["Rref"]
    hm = H_M * np.exp(beta[1])
    y = (np.r_[np.full(n, case["T0"]), np.full(n, case["C0"])]
         if start_state is None else np.asarray(start_state))
    times = np.asarray(times, dtype=float)
    results = np.empty((len(times), 2*n))
    start_idx = times == start_time
    results[start_idx] = y
    switch = case["switch"]
    stages = [(switch, case["eq"][0]), (max(times), case["eq"][1])]
    if start_time >= switch:
        stages = stages[1:]
    for end, eq in stages:
        end = min(end, max(times))
        if end <= start_time:
            continue

        def rhs(_time, state):
            temp, c = state[:n], state[n:]
            a, k, d = properties(temp, c, beta[0])
            r = rref*np.sqrt((1+KAPPA*(weight@c))/(1+KAPPA*C_REF))
            omega = 7200/(volumes*r*r)
            surface = hm*(c[-1]-eq)
            q = H_T*(temp[-1]-case["Ta"])+LATENT*RHO_D0*(rref/r)**2*surface
            kf = 2*k[:-1]*k[1:]/(k[:-1]+k[1:])
            df = 2*d[:-1]*d[1:]/(d[:-1]+d[1:])
            zeros = np.zeros_like(temp[:1])
            ft = np.concatenate((zeros, kf*np.diff(temp, axis=0)/spacing, (-r*q)[None, :]))
            fc = np.concatenate((zeros, df*np.diff(c, axis=0)/spacing, (-r*surface)[None, :]))
            return np.concatenate((omega*np.diff(face_radii*ft, axis=0)/a,
                                   omega*np.diff(face_radii*fc, axis=0)))

        idx = (times > start_time) & (times <= end)
        evaluation = np.unique(np.r_[times[idx], end])
        sol = solve_ivp(rhs, (start_time, end), y, method="BDF", t_eval=evaluation,
                        rtol=3e-7, atol=3e-9, max_step=.22, vectorized=True)
        if not sol.success or not np.isfinite(sol.y).all() or np.min(sol.y[n:]) <= 0:
            raise RuntimeError(f"FV integration failed n={n}: {sol.message}")
        results[idx] = sol.y[:, :idx.sum()].T
        y = sol.y[:, -1]
        start_time = end
    return results


def project(states, source_n, target_x):
    nodes = grid(source_n)[0]
    t = PchipInterpolator(nodes, states[..., :source_n], axis=-1)(target_x)
    c = PchipInterpolator(nodes, states[..., source_n:], axis=-1)(target_x)
    return np.stack((t, c), -1)


def relative(y, truth, w):
    scale = truth + np.array([273.15, 0.])
    return 100*np.sqrt(np.sum(w[None, :, None]*(y-truth)**2, axis=1) /
                       np.sum(w[None, :, None]*scale**2, axis=1))


def obs(y, n):
    return np.stack((y[..., n:]@grid(n)[2], y[..., n-1]), -1)


def inner_reference(case, beta, times):
    coarse = simulate(case, beta, times, 129)
    fine = simulate(case, beta, times, 257)
    nodes, _, w = grid(257)
    error = relative(project(coarse, 129, nodes), project(fine, 257, nodes), w)
    if np.max(error[:, 1]) <= .35:
        return fine, 257, float(error[:, 1].max())
    extra = simulate(case, beta, times, 513)
    nodes, _, w = grid(513)
    error = relative(project(fine, 257, nodes), project(extra, 513, nodes), w)
    if np.max(error[:, 1]) > .35:
        raise RuntimeError(f"Reference resolution check failed: {error[:, 1].max()}")
    return extra, 513, float(error[:, 1].max())


def finite_volume(local, sa, sb, za, zb, ref_a, ref_b):
    began = time.perf_counter()
    n = 65
    tt = np.unique(np.r_[MASS_TIMES, TEMP_TIMES])
    ci = np.searchsorted(tt, MASS_TIMES)
    ti = np.searchsorted(tt, TEMP_TIMES)

    def residual(beta):
        y = obs(simulate(sa, beta, tt, n), n)
        return np.r_[(y[ci, 0]-local["mass_y"])/SIGMA[0],
                     (y[ti, 1]-local["temp_y"])/SIGMA[1]]

    fits = [least_squares(residual, b0, method="trf", bounds=(-.6, .6),
                          max_nfev=55, diff_step=1e-3, ftol=2e-8, xtol=2e-8)
            for b0 in BETA_STARTS]
    best = min(fits, key=lambda fit: fit.cost)
    inverse_s = time.perf_counter() - began
    future_a = simulate(sa, best.x, SCORING_TIMES, n)
    future_b = simulate(sb, best.x, SCORING_TIMES, n)
    return dict(method="FV65", beta=best.x.tolist(), fit_objective=float(best.cost*2),
                starts=[dict(nfev=int(f.nfev), status=int(f.status),
                             objective=float(2*f.cost), beta=f.x.tolist()) for f in fits],
                inverse_s=inverse_s, elapsed_s=time.perf_counter()-began,
                eval_A=relative(project(future_a, n, grid(za)[0]), ref_a, grid(za)[2]).tolist(),
                eval_B=relative(project(future_b, n, grid(zb)[0]), ref_b, grid(zb)[2]).tolist())


def make_case(job):
    directory, split, index = job
    start = time.monotonic()
    public = directory / split / "public" / f"case_{index:03d}.json"
    private = directory / split / "private" / f"case_{index:03d}.npz"
    comparison = directory / split / "fv" / f"case_{index:03d}.json"
    if public.exists() and private.exists() and comparison.exists():
        return split, index, "cached"
    seed, sa, sb, beta = config(index, split)
    tr = np.unique(np.r_[0., MASS_TIMES, TEMP_TIMES, SCORING_TIMES])
    a, na, ea = inner_reference(sa, beta, tr)
    b, nb, eb = inner_reference(sb, beta, SCORING_TIMES)
    noise = np.random.default_rng(seed+710)
    ob = obs(a, na)
    ci = np.searchsorted(tr, MASS_TIMES)
    ti = np.searchsorted(tr, TEMP_TIMES)
    ia = np.searchsorted(tr, SCORING_TIMES)
    ref_a = project(a[ia], na, grid(na)[0])
    ref_b = project(b, nb, grid(nb)[0])
    local = dict(index=index, split=split, source=sa, transfer=sb, mass_t=MASS_TIMES.tolist(),
                 temp_t=TEMP_TIMES.tolist(), mass_y=(ob[ci, 0]+noise.normal(0, SIGMA[0], len(ci))).tolist(),
                 temp_y=(ob[ti, 1]+noise.normal(0, SIGMA[1], len(ti))).tolist())
    tmp = private.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, beta=beta, truth_A=ref_a, truth_B=ref_b,
                        x_A=grid(na)[0], x_B=grid(nb)[0], w_A=grid(na)[2], w_B=grid(nb)[2],
                        convergence=np.array([ea, eb]), ref_n=np.array([na, nb]))
    tmp.replace(private)
    write_json(comparison, finite_volume(local, sa, sb, na, nb, ref_a, ref_b))
    write_json(public, local)
    return split, index, f"{time.monotonic()-start:.2f}s"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dev", type=int, default=4)
    parser.add_argument("--cases", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = []
    for split, count in (("dev", args.dev), ("test", args.cases)):
        for part in ("public", "private", "fv"):
            (args.directory / split / part).mkdir(parents=True, exist_ok=True)
        jobs.extend((args.directory, split, i) for i in range(count))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split, index, status in pool.map(make_case, jobs, chunksize=1):
            print("reference", split, index, status, flush=True)
    assets = {}
    for f in sorted(args.directory.glob("*/*/case_*")):
        assets[str(f.relative_to(args.directory))] = hashlib.sha256(f.read_bytes()).hexdigest()
    write_json(args.directory / "reference_manifest.json", dict(dev=args.dev, cases=args.cases,
                scoring_times=SCORING_TIMES.tolist(), assets=assets, max_grid_difference_pct=.35))


if __name__ == "__main__":
    main()
