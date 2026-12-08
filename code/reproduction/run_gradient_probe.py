"""Compare early post-switch moisture gradients on the frozen v22 cases."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from sparse_fv_reference import simulate as simulate_sparse
from v15.graded_physics import C_REF, H_M, KAPPA, grid, properties
from v19 import references as fv
from v20.stepper import RadialNetwork, Settings, integrate


SECONDS_AFTER_SWITCH = np.array([15, 30, 60, 120, 300], dtype=float)
PROBE_DEPTH_MM = np.array([0.05, 0.15, 0.50], dtype=float)
LAYER_DEPTH_MM = np.linspace(0, 0.50, 41)
FV_GRIDS = (65, 129, 257)
GRADIENT_LIMIT = 5.0
REFERENCE_LIMIT = 0.5


def radius(case, means):
    return case["Rref"] * np.sqrt((1 + KAPPA * means) / (1 + KAPPA * C_REF))


def relative_error(value, target):
    return float(100 * np.linalg.norm(value - target) / np.linalg.norm(target))


def read_case(data, index):
    name = f"case_{index:03d}"
    public = json.loads((data / "public" / f"{name}.json").read_text(encoding="utf8"))
    with np.load(data / "private" / f"{name}.npz") as private:
        beta = private["beta"].copy()
    return public, beta


def finite_volume_observables(case, beta, states, nodes):
    xi, faces, weights = grid(nodes)
    temp = states[:, :nodes]
    moisture = states[:, nodes:]
    radii = radius(case, moisture @ weights)
    diffusion = properties(temp[:, -1], moisture[:, -1], beta[0])[2]
    surface_gradient = -H_M * np.exp(beta[1]) * (moisture[:, -1] - case["eq"][1]) / diffusion

    layer = []
    flux_gradients = []
    cubic_gradients = []
    for values, r, gradient in zip(moisture, radii, surface_gradient):
        probes = 1 - PROBE_DEPTH_MM / (1000 * r)
        layer_points = 1 - LAYER_DEPTH_MM / (1000 * r)
        # The interior face flux divided by its diffusivity gives this slope.
        face_slopes = np.r_[0.0, np.diff(values) / (r * np.diff(xi)), gradient]
        flux_gradients.append(PchipInterpolator(faces, face_slopes)(probes))
        cubic = CubicSpline(xi, values, bc_type=((1, 0.0), (1, r * gradient)))
        cubic_gradients.append(cubic(probes, 1) / r)
        layer.append(PchipInterpolator(xi, values)(layer_points))
    return dict(gradient_flux=np.array(flux_gradients),
                gradient_cubic=np.array(cubic_gradients), moisture=np.array(layer), radius=radii)


def fixed_feature_observables(case, beta, times, settings, network):
    coefficients, audit, retries = integrate(case, beta, times, settings, network)
    moisture = coefficients[:, 1]
    radii = radius(case, moisture @ network.mean_w)
    probes = 1 - PROBE_DEPTH_MM[None, :] / (1000 * radii[:, None])
    layer_points = 1 - LAYER_DEPTH_MM[None, :] / (1000 * radii[:, None])
    dz = np.einsum("tdm,tm->td", network.gradient(probes**2), moisture)
    gradient = 2 * probes * dz / radii[:, None]
    layer = np.einsum("tdm,tm->td", network.basis(layer_points**2), moisture)
    return dict(gradient=gradient, moisture=layer, radius=radii, steps=len(audit),
                retries=retries, max_mass_gap=max(row["mass_gap"] for row in audit),
                max_robin_gap=max(row["bc_gap"] for row in audit))


def timed(function):
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    result = function()
    elapsed = dict(wall_seconds=time.perf_counter() - wall_start,
                   cpu_seconds=time.process_time() - cpu_start)
    return result, elapsed


def check_reference(case, beta, times, original_fv65):
    runs = (
        (513, (3e-9, 10)),
        (1025, (3e-9, 10)),
        (1025, (3e-10, 5)),
    )
    computed = []
    invariants = []
    for nodes, precision in runs:
        states, invariant = simulate_sparse(case, beta, times, nodes, precision)
        computed.append(finite_volume_observables(case, beta, states, nodes))
        invariants.append(invariant)
    coarse, fine, tight = computed
    gradient = tight["gradient_cubic"]
    sparse_65_states, invariant = simulate_sparse(case, beta, times, 65, (3e-7, 0.22 * 3600))
    sparse_65 = finite_volume_observables(case, beta, sparse_65_states, 65)
    invariants.append(invariant)
    if max(invariants) > 1e-8:
        raise RuntimeError(f"Sparse FV moisture balance invariant failed: {max(invariants)}")
    checks = dict(
        grid_gradient_change_pct=relative_error(coarse["gradient_cubic"], fine["gradient_cubic"]),
        time_gradient_change_pct=relative_error(fine["gradient_cubic"], gradient),
        reconstruction_change_pct=relative_error(tight["gradient_flux"], gradient),
        grid_layer_change_pct=relative_error(coarse["moisture"], fine["moisture"]),
        time_layer_change_pct=relative_error(fine["moisture"], tight["moisture"]),
        sparse_dense_check_65_pct=relative_error(sparse_65["gradient_cubic"],
                                                original_fv65["gradient_cubic"]),
    )
    return tight, checks


def score(prediction, gradient, reference, elapsed):
    grad = prediction[gradient]
    truth = reference["gradient_cubic"]
    return dict(gradient_error_pct=relative_error(grad, truth),
                layer_error_pct=relative_error(prediction["moisture"], reference["moisture"]),
                gradient_by_time_error_pct=[relative_error(a, b) for a, b in zip(grad, truth)],
                gradient_values=grad.tolist(), **elapsed)


def run_job(job):
    data, output, index, batch = job
    result_path = output / f"case_{index:03d}_{batch}.json"
    if result_path.is_file():
        return json.loads(result_path.read_text(encoding="utf8"))

    public, beta = read_case(data, index)
    case = public["source" if batch == "A" else "transfer"]
    times = case["switch"] + SECONDS_AFTER_SWITCH / 3600
    start = time.perf_counter()

    settings = Settings()
    network = RadialNetwork(settings)
    half = replace(settings, max_step_h=settings.max_step_h / 2,
                   first_step_h=settings.first_step_h / 2)
    feature, feature_time = timed(
        lambda: fixed_feature_observables(case, beta, times, settings, network))
    feature_half, half_time = timed(
        lambda: fixed_feature_observables(case, beta, times, half, network))
    finite = {}
    for n in FV_GRIDS:
        def evaluate(nodes=n):
            states = fv.simulate(case, beta, times, nodes)
            return finite_volume_observables(case, beta, states, nodes)
        finite[n] = timed(evaluate)

    reference, checks = check_reference(case, beta, times, finite[65][0])
    methods = dict(feature=score(feature, "gradient", reference, feature_time),
                   feature_half_step=score(feature_half, "gradient", reference, half_time))
    for name, result in (("feature", feature), ("feature_half_step", feature_half)):
        methods[name].update({key: result[key] for key in
                              ("steps", "retries", "max_mass_gap", "max_robin_gap")})
    for n, (result, elapsed) in finite.items():
        methods[f"fv{n}_flux"] = score(result, "gradient_flux", reference, elapsed)
        methods[f"fv{n}_cubic"] = score(result, "gradient_cubic", reference, elapsed)

    record = dict(index=index, batch=batch, drop=public["strata"][f"drop_{batch}"],
                  window=public["strata"][f"time_{batch}"], case=case, beta=beta.tolist(),
                  reference_checks=checks, reference_pass=max(checks.values()) <= REFERENCE_LIMIT,
                  reference_gradient=reference["gradient_cubic"].tolist(),
                  reference_radius_m=reference["radius"].tolist(),
                  feature_half_step_change_pct=relative_error(feature["gradient"], feature_half["gradient"]),
                  methods=methods, total_wall_seconds=time.perf_counter() - start)
    fv.write_json(result_path, record)
    return record


def describe(rows, name):
    scores = [row["methods"][name] for row in rows]
    gradient = np.array([s["gradient_error_pct"] for s in scores])
    per_time = np.array([s["gradient_by_time_error_pct"] for s in scores])
    indices = sorted({row["index"] for row in rows})
    paired = [[row["methods"][name]["gradient_error_pct"] for row in rows
               if row["index"] == index] for index in indices]
    return dict(mean_gradient_error_pct=float(gradient.mean()),
                median_gradient_error_pct=float(np.median(gradient)),
                max_gradient_error_pct=float(gradient.max()),
                median_gradient_by_time_error_pct=np.median(per_time, axis=0).tolist(),
                trajectories_below_limit=int(np.sum(gradient < GRADIENT_LIMIT)),
                pairs_below_limit=sum(len(values) == 2 and max(values) < GRADIENT_LIMIT
                                      for values in paired),
                median_layer_error_pct=float(np.median([s["layer_error_pct"] for s in scores])),
                median_cpu_seconds=float(np.median([s["cpu_seconds"] for s in scores])),
                median_wall_seconds=float(np.median([s["wall_seconds"] for s in scores])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indices", nargs="+", type=int, default=list(range(88, 100)))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(args.data, args.output, index, batch)
            for index in args.indices for batch in ("A", "B")]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for record in pool.map(run_job, jobs):
            rows.append(record)
            print(f"case {record['index']} {record['batch']}: "
                  f"feature={record['methods']['feature']['gradient_error_pct']:.4g}% "
                  f"fv65_flux={record['methods']['fv65_flux']['gradient_error_pct']:.4g}% "
                  f"fv65_cubic={record['methods']['fv65_cubic']['gradient_error_pct']:.4g}% "
                  f"ref_check={max(record['reference_checks'].values()):.4g}% "
                  f"elapsed={record['total_wall_seconds']:.1f}s", flush=True)
    methods = rows[0]["methods"].keys()
    groups = {"all": rows}
    groups.update({drop: [row for row in rows if row["drop"] == drop] for drop in ("small", "large")})
    summary = dict(
        cases=args.indices, trajectories=len(rows), seconds_after_switch=SECONDS_AFTER_SWITCH.tolist(),
        probe_depth_mm=PROBE_DEPTH_MM.tolist(), gradient_limit_pct=GRADIENT_LIMIT,
        reference_limit_pct=REFERENCE_LIMIT, verified_references=sum(row["reference_pass"] for row in rows),
        reference_check_max_pct={name: max(row["reference_checks"][name] for row in rows)
                                 for name in rows[0]["reference_checks"]},
        feature_step_change_max_pct=max(row["feature_half_step_change_pct"] for row in rows),
        feature_step_change_median_pct=float(np.median([row["feature_half_step_change_pct"] for row in rows])),
        groups={key: {name: describe(group, name) for name in methods}
                for key, group in groups.items() if group},
    )
    fv.write_json(args.output / "summary.json", summary)
    print(f"Completed {len(rows)} trajectories; "
          f"{summary['verified_references']} met the reference check.", flush=True)


if __name__ == "__main__":
    main()
