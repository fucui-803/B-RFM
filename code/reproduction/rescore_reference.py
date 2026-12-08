"""Rescore frozen inverse predictions and reproduce the forward verification."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from build_reference_fields import DEV, EXTENDED, HUMIDITY, OLD, RESULTS, read
from v19.references import CUTOFF, SCORING_TIMES, relative, write_json
from v20.inverse import sha
from v20.stepper import RadialNetwork, Settings, integrate
from v21.protocol import CASES, EVENT_OFFSETS
from v21.queue import job_path
from v21.score import paired, summarize
from v23.run import summarize as summarize_humidity


def case_token(index):
    return f"case_{index:03d}"


@lru_cache(maxsize=100)
def target(output, group, index, batch):
    if group == "constant" and batch == "B" or group in ("budget_2x", "noise_3x"):
        group = "nominal"
    path = output / "reference" / group / f"{case_token(index)}_{batch}.npz"
    with np.load(path) as archive:
        return {key: archive[key] for key in ("times", "truth", "xi", "weight", "beta")}


def checked_run(root, group, method, index, seed, public):
    folder = job_path(root, (group, method, index, seed))
    facts = read(folder / "complete.json")
    saved = folder / "predictions.npz"
    assert (sha(public), sha(saved)) == (facts["public_sha256"], facts["prediction_sha256"]), saved
    return saved


def one(output, root, group, method, row):
    index = row["index"]
    token = case_token(index)
    public = root / "data" / group / "public" / f"{token}.json"
    case = read(public)
    saved = checked_run(root, group, method, index, row.get("seed"), public)
    result = dict(row, relative_pct=dict(row["relative_pct"]))
    phase = {}
    with np.load(saved) as pred:
        for batch, arm in (("A", "source"), ("B", "transfer")):
            ref = target(output, "constant" if root == HUMIDITY else group, index, batch)
            np.testing.assert_array_equal(pred[f"time_{batch}"], ref["times"])
            parameter = 100 * np.abs(np.expm1(pred["beta"] - ref["beta"]))
            np.testing.assert_allclose(parameter, [row["relative_pct"][k] for k in ("D", "hm")],
                                       rtol=5e-6, atol=1e-7)
            field = PchipInterpolator(pred["xi"], pred[batch], axis=1)(ref["xi"])
            errors = relative(field, ref["truth"], ref["weight"])
            result["relative_pct"][f"{batch}18_C"] = float(errors[-1, 1])
            if f"{batch}18_T" in result["relative_pct"]:
                result["relative_pct"][f"{batch}18_T"] = float(errors[-1, 0])
            phase[batch] = {str(time): float(err) for time, err in zip(ref["times"], errors[:, 1])}
            if root != HUMIDITY:
                outer = ref["xi"] >= .85
                event = case[arm]["switch"] + np.array(EVENT_OFFSETS)
                idx = np.searchsorted(ref["times"], event)
                np.testing.assert_array_equal(ref["times"][idx], event)
                errs = relative(field[idx][:, outer], ref["truth"][idx][:, outer], ref["weight"][outer])
                for minutes, error in zip((15, 30), errs[:, 1]):
                    result["relative_pct"][f"{batch}_event{minutes}_shell_C"] = float(error)
    return dict(result, phase_C_pct=phase)


def score_original(output):
    study = read(OLD / "study_summary.json")
    boot = np.random.default_rng(32214).integers(len(CASES), size=(20000, len(CASES)))
    for group, scenario in study["outcomes"].items():
        for method, rows in scenario["all_seed_rows"].items():
            starts = [[one(output, OLD, group, method, row) for row in trials] for trials in rows]
            scenario["all_seed_rows"][method] = starts
        cases = {}
        for method, rows in scenario["case_rows"].items():
            cases[method] = [one(output, OLD, group, method, row) for row in rows]
        scenario["case_rows"] = cases
        scenario["summary"] = {method: summarize(rows) for method, rows in cases.items()}
        scenario["paired"] = {method: paired(cases["full"], rows, boot) for method, rows in cases.items()
                              if method != "full"}
    write_json(output / "study_summary.json", study)
    return study


def score_extended(output, study):
    record = read(EXTENDED / "summary.json")
    nominal = study["outcomes"]["nominal"]["case_rows"]
    boot = np.random.default_rng(34521).integers(len(CASES), size=(20000, len(CASES)))
    for method, group in record["budget_comparison"].items():
        group["starts_2x"] = [[one(output, EXTENDED, "budget_2x", method, row) for row in rows]
                             for rows in group["starts_2x"]]
        group["cases_2x"] = [one(output, EXTENDED, "budget_2x", method, row) for row in group["cases_2x"]]
        group["original"] = summarize(nominal[method])
        group["doubled"] = summarize(group["cases_2x"])
        group["paired_2x_minus_1x"] = paired(nominal[method], group["cases_2x"], boot)
    combined = {}
    for method, group in record["additional_12"].items():
        if "starts" in group:
            group["starts"] = [[one(output, EXTENDED, "new_cases", method, row) for row in rows]
                               for rows in group["starts"]]
        group["cases"] = [one(output, EXTENDED, "new_cases", method, row) for row in group["cases"]]
        group["metrics"] = summarize(group["cases"])
        original = record["budget_comparison"].get(method, {}).get("cases_2x", nominal[method])
        combined[method] = summarize(original + group["cases"])
    record["combined_24"] = combined
    extra = record["additional_12"]
    record["paired_expanded_fv"] = paired(extra["full"]["cases"], extra["fv"]["cases"], boot)
    write_json(output / "expanded_summary.json", record)
    return record


def score_humidity(output, study):
    record = read(HUMIDITY / "summary.json")
    boot = np.random.default_rng(92123).integers(len(CASES), size=(20000, len(CASES)))
    for level, methods in record["outcomes"].items():
        for method, arm in methods.items():
            switch = study["outcomes"][level]["case_rows"][method]
            constant = [one(output, HUMIDITY, level, method, row) for row in arm["rows_constant"]]
            arm.update(rows_switch=switch, rows_constant=constant,
                       switch=summarize_humidity(switch), constant=summarize_humidity(constant))
            for key in arm["comparison"]:
                d = np.array([a["relative_pct"][key] - b["relative_pct"][key] for a, b in zip(switch, constant)])
                arm["comparison"][key] = dict(mean_switch_minus_constant_pp=float(d.mean()),
                    bootstrap95_pp=np.percentile(d[boot].mean(axis=1), [2.5, 97.5]).tolist(),
                    count_switch_lower=int((d < 0).sum()))
    write_json(output / "humidity_summary.json", record)


def step_dev(output):
    rows = []
    for index in range(4):
        for batch in "AB":
            ref = target(output, "dev", index, batch)
            with np.load(DEV / f"{case_token(index)}_{batch}.npz") as data:
                np.testing.assert_array_equal(data["times"], ref["times"])
                std, half = [PchipInterpolator(data["xi"], data[key], axis=1)(ref["xi"])
                             for key in ("dt_field", "half_dt_field")]
            errors = [float(relative(field, truth, ref["weight"])[-1, 1])
                      for field, truth in ((std, ref["truth"]), (half, ref["truth"]), (std, half))]
            rows.append(dict(index=index, batch=batch, standard=errors[0], half=errors[1],
                             relative_step_change=errors[2]))
    return rows


def held_out_worker(job):
    output, index = job
    token = case_token(index)
    origin = RESULTS / "v20_implicit_pinn_20261119"
    run = origin / "independent_confirmation" / token
    saved = run / "predictions.npz"
    public = origin / "fresh" / "test" / "public" / f"{token}.json"
    facts = read(run / "complete.json")
    assert (sha(public), sha(saved)) == (facts["public_sha256"], facts["prediction_sha256"])
    case = read(public)
    params = Settings(**facts["settings"])
    fine = replace(params, max_step_h=params.max_step_h / 2, first_step_h=params.first_step_h / 2)
    network = RadialNetwork(fine)
    history_t = np.unique(np.r_[case["mass_t"], case["temp_t"], SCORING_TIMES[SCORING_TIMES <= CUTOFF]])
    with np.load(saved) as archive:
        beta = archive["beta"]
        np.testing.assert_array_equal(archive["times"], SCORING_TIMES)
        history, _, _ = integrate(case["source"], beta, history_t, fine, network)
        a, _, _ = integrate(case["source"], beta, SCORING_TIMES[SCORING_TIMES>CUTOFF],
                            fine, network, start=(CUTOFF, history[-1]))
        b, _, _ = integrate(case["transfer"], beta, SCORING_TIMES, fine, network)
        refined = dict(A=np.concatenate((history[np.searchsorted(history_t, SCORING_TIMES[:3])], a)), B=b)
        result = {}
        for batch in "AB":
            ref = target(output, "nominal", index, batch)
            spot = np.searchsorted(ref["times"], SCORING_TIMES)
            np.testing.assert_array_equal(ref["times"][spot], SCORING_TIMES)
            std, half = [np.stack([network.field(state, ref["xi"]) for state in states])
                         for states in (archive[f"coeff_{batch}"], refined[batch])]
            result[batch] = dict(half_error_pct=float(relative(half, ref["truth"][spot], ref["weight"])[-1, 1]),
                                 step_change_pct=float(relative(std, half, ref["weight"])[-1, 1]))
    return dict(index=index, fields=result)


def profile_archive(output, study):
    rows = study["outcomes"]["nominal"]["case_rows"]["full"]
    order = sorted(rows, key=lambda row: (row["relative_pct"]["B_event15_shell_C"], row["index"]))
    first = order[(len(order)-1)//2]["index"]
    noisy = study["outcomes"]["noise_3x"]["case_rows"]["full"]
    second = max(noisy, key=lambda row: row["relative_pct"]["A18_C"])["index"]
    binary = {}
    for group, index, batch in (("nominal", first, "B"), ("noise_3x", second, "A")):
        stem = case_token(index)
        config = OLD / "data" / group / "public" / f"{stem}.json"
        requested = read(config)["transfer"]["switch"] + .25 if batch == "B" else 18.
        ref = target(output, group, index, batch)
        step = np.searchsorted(ref["times"], requested)
        assert ref["times"][step] == requested
        binary[f"{batch}_case"] = index
        binary[f"{batch}_xi"] = ref["xi"]
        binary[f"{batch}_reference"] = ref["truth"][step,:,1]
        for method in ("full", "fv"):
            file = checked_run(OLD, group, method, index, None, config)
            with np.load(file) as pred:
                np.testing.assert_array_equal(pred[f"time_{batch}"], ref["times"])
                binary[f"{batch}_pred_xi"] = pred["xi"]
                binary[f"{batch}_{method}"] = pred[batch][step,:,1]
    np.savez_compressed(output / "profiles.npz", **binary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    out = args.output
    study = score_original(out)
    score_extended(out, study)
    score_humidity(out, study)
    profile_archive(out, study)
    with ProcessPoolExecutor(args.workers) as pool:
        holdout = list(pool.map(held_out_worker, [(out, case) for case in CASES]))
    write_json(out / "step_validation.json", dict(dev=step_dev(out), holdout=holdout))
    print("Rescored original, expanded, and humidity-control predictions and both timestep checks.", flush=True)


if __name__ == "__main__":
    main()
