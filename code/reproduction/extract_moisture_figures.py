"""Run at the experiment project root with the compact benchmark on PYTHONPATH."""

import json
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import PchipInterpolator

from v15.graded_physics import C_REF, KAPPA
from v20.inverse import sha
import compare_compact_fields as compact


RESULTS = Path("results")


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def lower_middle(rows, key):
    return sorted(rows, key=lambda row: (key(row), row["index"]))[(len(rows) - 1) // 2]


def endpoint_average(row):
    error = row["relative_pct"]
    return (error["A18_C"] + error["B18_C"]) / 2


def cross_sections(output):
    root = RESULTS / "v21_paired_20261119"
    summary = read_json(root / "study_summary.json")
    assert summary["verification"] == "passed"
    rows = summary["outcomes"]["nominal"]["case_rows"]["full"]
    assert len(rows) == 12
    row = lower_middle(rows, endpoint_average)
    index = row["index"]
    stem = f"case_{index:03d}"
    inputs = root / "data" / "nominal" / "public" / f"{stem}.json"
    run = root / "runs" / "nominal" / "full" / stem
    predictions = run / "predictions.npz"
    provenance = read_json(run / "complete.json")
    assert provenance["public_sha256"] == sha(inputs)
    assert provenance["prediction_sha256"] == sha(predictions)
    setups = read_json(inputs)
    hours = np.array([6, 12, 18])
    fields, radii, means = [], [], []
    with np.load(predictions) as pred:
        xi = pred["xi"]
        nodes, weights = leggauss(3)
        half_width = np.diff(xi) / 2
        centers = (xi[1:] + xi[:-1]) / 2
        quadrature_xi = centers[:, None] + half_width[:, None] * nodes
        area_weights = 2 * quadrature_xi * half_width[:, None] * weights
        for label, setup in (("A", "source"), ("B", "transfer")):
            times = pred[f"time_{label}"]
            ids = np.searchsorted(times, hours)
            np.testing.assert_array_equal(times[ids], hours)
            reported = pred[label][ids, :, 1]
            cubic = PchipInterpolator(xi, reported, axis=1)
            mean = np.sum(cubic(quadrature_xi) * area_weights, axis=(1, 2))
            radius = 1000 * setups[setup]["Rref"] * np.sqrt(
                (1 + KAPPA * mean) / (1 + KAPPA * C_REF)
            )
            fields.append(reported)
            means.append(mean)
            radii.append(radius)
        np.savez_compressed(
            output / "cross_section_fields.npz", hours=hours, xi=xi, moisture=fields,
            mean_moisture=means, radius_mm=radii, index=index, beta=pred["beta"],
            endpoint_average_pct=endpoint_average(row),
            switch_h=[setups[label]["switch"] for label in ("source", "transfer")],
        )
    print(f"Cross sections: case {index}, mean endpoint error {endpoint_average(row):.6f}%")
    print("Radii (mm):", np.array(radii))
    print("Area means (kg/kg):", np.array(means))
    print("Surface and center (kg/kg):", np.array(fields)[:, :, [0, -1]])


def near_surface(output):
    root = RESULTS / "post_switch_gradient_20261206"
    study = read_json(root / "method_diagnostic" / "compact_fields_robust.json")
    feature_key = "feature"
    fv_key = "fv129_compact_near_slope"
    metric_key = "dense_gradient_pct"
    candidates = [row for row in study["rows"]
                  if row["batch"] == "B" and row["index"] not in (90, 94, 98)]
    assert len(candidates) == 9
    row = lower_middle(candidates, lambda item: item["metrics"][feature_key][metric_key])
    index = row["index"]
    stem = f"case_{index:03d}"
    inputs = RESULTS / "v22_extended_20261119" / "data" / "new_cases"
    case = read_json(inputs / "public" / f"{stem}.json")["transfer"]
    with np.load(inputs / "private" / f"{stem}.npz") as private:
        beta = private["beta"].copy()
    previous = read_json(root / "sparse" / "metrics" / f"{stem}_B.json")
    assert previous["case"] == case and np.array_equal(previous["beta"], beta)
    assert previous["reference_pass"]
    times = case["switch"] + compact.SECONDS / 3600
    dense_states, mass_gap = compact.sparse_reference(case, beta, times, 1025, (3e-10, 5))
    assert mass_gap < 1e-8
    reference, _, _, _ = compact.fv_series(case, beta, dense_states, 1025, {})
    assert compact.relative([rec[2] for rec in reference], previous["reference_gradient"]) < 1e-7

    network = compact.model.RadialNetwork(compact.model.Settings())
    feature, _ = compact.feature_series(case, beta, times, network)
    projector = compact.CompactProjection(network, .001, near_weight=30.)
    states = compact.simulate(case, beta, times, 129)
    _, _, reconstructed, _ = compact.fv_series(case, beta, states, 129, {fv_key: projector})
    fv = reconstructed[fv_key]
    errors = []
    for records, name in ((feature, feature_key), (fv, fv_key)):
        error = compact.measure(records, reference)[metric_key]
        np.testing.assert_allclose(error, row["metrics"][name][metric_key], rtol=2e-5, atol=1e-8)
        errors.append(error)
    np.savez_compressed(
        output / "near_surface_gradients.npz", seconds=compact.SECONDS, index=index, beta=beta,
        switch_h=case["switch"], depth_mm=compact.DENSE_DEPTH_MM, error_pct=errors,
        gradient_ref=[rec[5] for rec in reference], gradient_feature=[rec[5] for rec in feature],
        gradient_fv129=[rec[5] for rec in fv],
    )
    print(f"Near-surface gradients: case {index} B, aggregate errors {errors}")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    cross_sections(folder)
    near_surface(folder)
