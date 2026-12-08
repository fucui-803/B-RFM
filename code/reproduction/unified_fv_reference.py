"""Equivalent finite-volume system with an auxiliary mean and a sparse BDF Jacobian."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, csr_matrix, diags

from v15.graded_physics import C_REF, H_M, H_T, KAPPA, LATENT, RHO_D0, grid, properties


def jacobian_pattern(nodes):
    adjacent = diags([1.0, 1.0, 1.0], [-1, 0, 1], shape=(nodes, nodes), format="csr")
    mean_column = csr_matrix(np.ones((nodes, 1)))
    last_moisture = csr_matrix(([1.0], ([0], [nodes - 1])), shape=(1, nodes))
    return bmat(
        [[adjacent, adjacent, mean_column],
         [adjacent, adjacent, mean_column],
         [csr_matrix((1, nodes)), last_moisture, csr_matrix([[1.0]])]],
        format="csc",
    )


def simulate(case, beta, times, nodes, precision):
    """Integrate the same conservative flux differences as v19.references.simulate."""
    x, faces, weights = grid(nodes)
    spacing = np.diff(x)[:, None]
    volumes = weights[:, None]
    face_radii = faces[:, None]
    hm = H_M * np.exp(beta[1])
    rref = case["Rref"]
    tolerance, post_switch_seconds = precision
    pattern = jacobian_pattern(nodes)
    state = np.r_[np.full(nodes, case["T0"]), np.full(nodes, case["C0"]), case["C0"]]
    times = np.asarray(times, dtype=float)
    switch = case["switch"]
    result = np.full((len(times), 2 * nodes), np.nan)
    result[times == 0] = state[:-1]
    invariants = []
    start = 0.0
    end_time = float(times[-1])
    early_end = min(switch + 300 / 3600, end_time)

    segments = (
        (min(switch, end_time), case["eq"][0], .22),
        (early_end, case["eq"][1], post_switch_seconds / 3600),
        (end_time, case["eq"][1], .22),
    )
    for end, eq, maximum_step in segments:
        if end <= start:
            continue

        def rhs(_time, values):
            temp, moisture = values[:nodes], values[nodes:2 * nodes]
            mean = values[-1]
            capacity, conductivity, diffusion = properties(temp, moisture, beta[0])
            r = rref * np.sqrt((1 + KAPPA * mean) / (1 + KAPPA * C_REF))
            omega = 7200 / (volumes * r**2)
            surface = hm * (moisture[-1] - eq)
            heat = H_T * (temp[-1] - case["Ta"]) + LATENT * RHO_D0 * (rref / r)**2 * surface
            k_face = 2 * conductivity[:-1] * conductivity[1:] / (conductivity[:-1] + conductivity[1:])
            d_face = 2 * diffusion[:-1] * diffusion[1:] / (diffusion[:-1] + diffusion[1:])
            zeros = np.zeros_like(temp[:1])
            ft = np.concatenate((zeros, k_face * np.diff(temp, axis=0) / spacing,
                                 (-r * heat)[None, :]))
            fc = np.concatenate((zeros, d_face * np.diff(moisture, axis=0) / spacing,
                                 (-r * surface)[None, :]))
            # Summing the moisture equations with the cell weights telescopes to this flux.
            mean_rate = -7200 * surface / r
            return np.concatenate((omega * np.diff(face_radii * ft, axis=0) / capacity,
                                   omega * np.diff(face_radii * fc, axis=0),
                                   mean_rate[None, :]))

        selection = (times > start) & (times <= end)
        evaluation = np.unique(np.r_[times[selection], end])
        sol = solve_ivp(rhs, (start, end), state, method="BDF", t_eval=evaluation,
                        rtol=tolerance, atol=tolerance / 100, max_step=maximum_step,
                        vectorized=True, jac_sparsity=pattern)
        if not sol.success or not np.isfinite(sol.y).all() or np.min(sol.y[nodes:2 * nodes]) <= 0:
            raise RuntimeError(f"Sparse FV reference failed for {nodes} nodes: {sol.message}")
        invariants.append(float(np.max(np.abs(weights @ sol.y[nodes:2 * nodes] - sol.y[-1]))))
        result[selection] = sol.y[:-1, :selection.sum()].T
        state = sol.y[:, -1]
        start = end

    if not np.isfinite(result).all():
        raise RuntimeError("A requested reference sample was not evaluated")
    return result, max(invariants, default=0.0)
