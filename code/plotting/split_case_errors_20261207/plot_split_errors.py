"""Draw two figures from the archived errors on the 1025-node reference grid."""

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUPPORT = ROOT.parent
PLOTS = ROOT / "figures"
DATA = SUPPORT / "unified_reference_20261207" / "data"

spec = spec_from_file_location(
    "original_error_plot",
    SUPPORT / "pinn_implicit_v23_case_names_20261124" / "plot_results.py",
)
original = module_from_spec(spec)
spec.loader.exec_module(original)


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf8"))


def series(data, groups, metric):
    return [(label, color, marker, [row["relative_pct"][metric] for row in data[key]])
            for key, label, color, marker in groups]


def draw(filename, case_rows, groups, expected, limits, ticks):
    fig, axes = original.plt.subplots(1, 2, figsize=(164/25.4, 58/25.4), layout="constrained")
    for ax, metric, title in zip(axes, ("A18_C", "B18_C"), ("（a）同工况续算", "（b）跨工况预测")):
        grouped = series(case_rows, groups, metric)
        assert all(len(values) == expected for _, _, _, values in grouped)
        assert all(limits[0] < value < limits[1] for *_, values in grouped for value in values)
        original.labeled_dot_panel(ax, grouped, limits, ticks, title, bottom=True)
    fig.savefig(PLOTS / filename)
    original.plt.close(fig)


def main():
    study = load("study_summary.json")["outcomes"]
    expanded = load("expanded_summary.json")
    compared = {}
    for method, *_ in original.METHODS:
        training = expanded["budget_comparison"].get(method)
        initial = training["cases_2x"] if training else study["nominal"]["case_rows"][method]
        compared[method] = initial + expanded["additional_12"][method]["cases"]
    perturbed = {key: outcomes["case_rows"]["full"] for key, outcomes in study.items()}
    assert all(list(row["index"] for row in outcomes) == list(range(64, 76))
               for outcomes in perturbed.values())
    minimum = min(row["relative_pct"][key] for outcomes in compared.values()
                  for row in outcomes for key in ("A18_C", "B18_C"))
    PLOTS.mkdir(exist_ok=True)
    with original.plt.rc_context(original.style()):
        draw("v23_method_errors.pdf", compared, original.METHODS, 24,
             (min(.02, .75 * minimum), 230), [.1, .5, 1, 5, 20, 100])
        draw("v23_perturbation_errors.pdf", perturbed, original.STRESSES, 12,
             (.02, 11), [.1, .5, 1, 5, 10])


if __name__ == "__main__":
    main()
