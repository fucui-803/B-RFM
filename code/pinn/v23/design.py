"""Build a time-mean-matched constant humidity intervention."""

import numpy as np

from v15.graded_physics import grid
from v19.references import CUTOFF, SIGMA, config, inner_reference, obs, project, simulate, write_json
from v20.inverse import sha
from v21.protocol import INDEX
from v21.score import load


LEVELS = ("nominal", "noise_3x")
METHODS = ("full", "fv")
METRICS = ("D", "hm", "A18_C", "B18_C")


def read_observations(case, times, n, beta, mass_idx, temp_idx):
    y = obs(simulate(case, beta, times, n), n)
    return np.r_[y[mass_idx, 0], y[temp_idx, 1]]


def sensitivity(case, beta, times, mass_idx, temp_idx, scale):
    def jac(step):
        perturbations = np.eye(2)*step
        cols = []
        for d in perturbations:
            upper = read_observations(case, times, 129, beta+d, mass_idx, temp_idx)
            lower = read_observations(case, times, 129, beta-d, mass_idx, temp_idx)
            cols.append((upper-lower)/(2*step*scale))
        return np.column_stack(cols)

    coarse, fine = jac(.002), jac(.001)
    diffusion, transfer = fine.T
    unique_h = transfer-diffusion*(diffusion@transfer)/(diffusion@diffusion)
    return dict(min_singular=float(np.linalg.svd(fine, compute_uv=False)[-1]),
                transfer_after_projecting_diffusion=float(np.linalg.norm(unique_h)),
                jacobian_step_disagreement_pct=float(100*np.linalg.norm(coarse-fine)/np.linalg.norm(fine)))


def build(job):
    index, frozen, output, digest = job
    name = INDEX.format(index, "json")
    fname = INDEX.format(index, "npz")
    inputs = {}
    for level in LEVELS:
        path = frozen/level/"public"/name
        if sha(path) != digest[f"{level}/public/{name}"]:
            raise RuntimeError(f"Frozen public observations changed: {index} {level}")
        inputs[level] = load(path)
    nominal = inputs["nominal"]
    seed, source, transfer, beta = config(index, "test")
    if (source, transfer) != (nominal["source"], nominal["transfer"]):
        raise RuntimeError(f"Frozen design mismatch: {index}")
    ts = source["switch"]
    high, low = source["eq"]
    mean = (ts*high+(CUTOFF-ts)*low)/CUTOFF
    constant = dict(source, switch=CUTOFF, eq=[mean, low])
    ref = frozen/"nominal"/"private"/fname
    if sha(ref) != digest[f"nominal/private/{fname}"]:
        raise RuntimeError(f"Frozen reference changed: {index}")
    with np.load(ref) as switched:
        truth = {k: switched[k].copy() for k in ("time_A", "time_B", "x_B", "w_B", "truth_B", "beta")}
        np.testing.assert_array_equal(truth["beta"], beta)
    mt, tt = np.array(nominal["mass_t"]), np.array(nominal["temp_t"])
    history = np.unique(np.r_[mt, tt])
    mi, ti = np.searchsorted(history, mt), np.searchsorted(history, tt)
    scale = np.r_[np.full(len(mt), SIGMA[0]), np.full(len(tt), SIGMA[1])]
    rand = np.random.default_rng(seed+710)
    draw = np.r_[rand.normal(0., SIGMA[0], len(mt)), rand.normal(0., SIGMA[1], len(tt))]
    time_a = truth["time_A"]
    requested = np.unique(np.r_[history, time_a])
    states, n, convergence = inner_reference(constant, beta, requested)
    x, _, weight = grid(n)
    truth.update(x_A=x, w_A=weight, truth_A=project(states[np.searchsorted(requested, time_a)], n, x),
                 reference_grid_change_pct=convergence)
    np.savez_compressed(output/"private"/fname, **truth)
    indices = np.searchsorted(requested, history)
    measurements = obs(states[indices], n)
    clean = np.r_[measurements[mi, 0], measurements[ti, 1]]
    old = [np.r_[inputs[level]["mass_y"], inputs[level]["temp_y"]] for level in LEVELS]
    # The prior arms were made from the same seeded measurement perturbation.
    np.testing.assert_allclose(old[1]-old[0], 2*draw, rtol=0., atol=5e-5)
    for factor, level in zip((1., 3.), LEVELS):
        data = clean+factor*draw
        public = dict(nominal, source=constant, time_A=time_a.tolist(), time_B=truth["time_B"].tolist(),
                      mass_y=data[:len(mt)].tolist(), temp_y=data[len(mt):].tolist())
        write_json(output/level/"public"/name, public)
    audit = dict(index=index, constant_equilibrium=mean,
                 nominal_noise_pair_check_max_abs=float(np.max(np.abs(old[1]-old[0]-2*draw))),
                 reference_grid_change_pct=float(convergence),
                 switch=sensitivity(source, beta, history, mi, ti, scale),
                 constant=sensitivity(constant, beta, history, mi, ti, scale))
    return audit
