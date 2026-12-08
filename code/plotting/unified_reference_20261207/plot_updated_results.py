"""Regenerate only the manuscript figures that use scored reference fields."""

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PLOTS = ROOT / "figures"


def from_archive(name, relative_path):
    spec = spec_from_file_location(name, ROOT.parent / relative_path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf8"))


def profiles():
    fig, axes = plt.subplots(1, 2, figsize=(164 / 25.4, 62 / 25.4), layout="constrained")
    series = (("reference", "1025节点参考解", "#262626", "-"),
              ("full", "本文方法", "#1B628C", "--"), ("fv", "有限体积", "#A54D17", "-."))
    with np.load(DATA / "profiles.npz") as data:
        for ax, batch, title in zip(
            axes, "BA", ("（a）湿度切换后15分钟", "（b）三倍观测噪声，第18小时")
        ):
            for key, label, color, style in series:
                xi = "xi" if key == "reference" else "pred_xi"
                x, field = data[f"{batch}_{xi}"], data[f"{batch}_{key}"]
                assert x.shape == field.shape and np.isfinite(field).all()
                ax.plot(x, field, color=color, lw=1.1, linestyle=style, label=label)
            ax.axvline(.85, color="#575757", lw=.65, linestyle=":")
            ax.set(xlim=(0, 1), title=title, xlabel="归一化径向位置 ξ",
                   ylabel="干基含水率（kg/kg）")
            ax.legend(loc="lower left", frameon=False, fontsize=8)
    fig.savefig(PLOTS / "v21_profiles.pdf")
    plt.close(fig)


def main():
    baseline = from_archive("baseline_plots", "pinn_implicit_v23_case_names_20261124/plot_results.py")
    baseline.PLOTS = PLOTS
    with plt.rc_context(baseline.style()):
        baseline.error_plots(read("study_summary.json"), read("expanded_summary.json"))
        baseline.paired_plots(read("humidity_summary.json"))
        profiles()
    moisture = from_archive("moisture_plots", "two_case_moisture_figures_20261207/plot_moisture_figures.py")
    moisture.FIGURES = PLOTS
    with np.load(DATA / "near_surface_gradients.npz") as data:
        moisture.near_surface(data)


if __name__ == "__main__":
    PLOTS.mkdir(exist_ok=True)
    main()
