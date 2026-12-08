"""Save the output coefficients used in the equal-storage experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

from build_reference_fields import EXTENDED, NODES, read
import compare_compact_fields as compact


def feature_coefficients(case, beta, times, network):
    captured = {}
    integrate = compact.previous.integrate

    def capture(case, beta, requested, settings, network):
        response = integrate(case, beta, requested, settings, network)
        captured.update(times=requested, states=response[0])
        return response

    with patch.object(compact.previous, "integrate", capture):
        records, _ = compact.feature_series(case, beta, times, network)
    selected = np.searchsorted(captured["times"], times)
    np.testing.assert_array_equal(captured["times"][selected], times)
    coefficients = captured["states"][selected]
    radius = [compact.radius(case, float(network.mean_w @ state[1])) for state in coefficients]
    return coefficients, radius, records


def fv_coefficients(case, beta, times, network, nodes):
    projection = compact.CompactProjection(network, .001, near_weight=30.)
    states = compact.simulate(case, beta, times, nodes)
    coeffs, radii, records = [], [], []
    for state in states:
        interpolation, radius, mean, ts, cs, slopes = compact.fv_snapshot(case, beta, nodes, state)
        coeff = projection.fit(interpolation, mean, ts, cs, slopes)
        observed = compact.observe(case, beta, compact.feature_field(network, coeff), radius, mean,
                                   np.sqrt(network.z), network.weight)
        coeffs.append(coeff)
        radii.append(radius)
        records.append(observed)
    return coeffs, radii, records


def export_one(job):
    study, destination, expected = job
    index, label = expected["index"], expected["batch"]
    stem = f"case_{index:03d}"
    case = read(EXTENDED / "data" / "new_cases" / "public" / f"{stem}.json")
    case = case["source" if label == "A" else "transfer"]
    with np.load(study / "reference" / "new_cases" / f"{stem}_{label}.npz") as ref:
        beta, times = ref["beta"], ref["early_times"]
        reference, *_ = compact.fv_series(case, beta, ref["fine_early"], NODES, {})
    net = compact.model.RadialNetwork(compact.model.Settings())
    feature = feature_coefficients(case, beta, times, net)
    methods = {"feature": feature}
    for nodes in (65, 97, 129, 257):
        methods[f"fv{nodes}_compact_near_slope"] = fv_coefficients(case, beta, times, net, nodes)

    arrays = dict(index=index, trajectory=label, beta=beta, time_h=times, seconds=compact.SECONDS,
                  xi=compact.CHECK_XI, depth_mm=compact.DENSE_DEPTH_MM,
                  reference_TC=[r[0] for r in reference], reference_dCdr=[r[5] for r in reference])
    for method, (coeffs, radii, records) in methods.items():
        expected_score = expected["metrics"][method]
        measured = compact.measure(records, reference)
        for key in ("full_moisture_pct", "full_temperature_pct", "dense_gradient_pct"):
            np.testing.assert_allclose(measured[key], expected_score[key], rtol=2e-5, atol=1e-8)
        assert np.asarray(coeffs).shape == (5, 2, 26)
        arrays[f"{method}_coefficients"] = coeffs
        arrays[f"{method}_r_m"] = radii
        arrays[f"{method}_TC"] = [row[0] for row in records]
        arrays[f"{method}_dCdr"] = [row[5] for row in records]
    np.savez_compressed(destination / f"{stem}_{label}.npz", **arrays)
    return index, label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    rows = read(args.study / "compact_summary.json")["rows"]
    args.destination.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        saved = list(pool.map(export_one, [(args.study, args.destination, row) for row in rows]))
    print(f"Saved and verified compact outputs for {len(saved)} trajectories.", flush=True)


if __name__ == "__main__":
    main()
