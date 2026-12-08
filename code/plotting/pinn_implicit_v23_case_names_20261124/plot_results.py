"""Draw the 24-case comparison and paired humidity-history errors."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib import ticker
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parents[2]/"pinn/results"
SUMMARY = RESULTS/"v21_paired_20261119/study_summary.json"
EXPANDED = RESULTS/"v22_extended_20261119/summary.json"
PAIRED = RESULTS/"v23_humidity_pair_20261122/summary.json"
PLOTS = ROOT/"figures"
FONT = Path("C:/Windows/Fonts/simhei.ttf")
METHODS = (
    ("full", "本文方法", "#1B628C", "o"),
    ("fv", "有限体积", "#383838", "s"),
    ("strong", "单时间窗 PINN", "#A54D17", "^"),
    ("march", "时间窗推进 PINN", "#813760", "D"),
)
STRESSES = (
    ("nominal", "基准观测", "#1B628C", "o"),
    ("boundary_bias", "边界闭合偏差", "#383838", "s"),
    ("noise_3x", "三倍观测噪声", "#A54D17", "^"),
)


def style():
    font_name = "Noto Sans CJK SC"
    if FONT.is_file():
        font_manager.fontManager.addfont(FONT)
        font_name = font_manager.FontProperties(fname=FONT).get_name()
    return {
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .7, "axes.labelsize": 8.5, "axes.titlesize": 9.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "font.family": ["DejaVu Sans", font_name], "font.size": 8.5,
        "mathtext.fontset": "stix", "pdf.fonttype": 42,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "figure.constrained_layout.h_pad": .05, "figure.constrained_layout.w_pad": .07,
    }


def labeled_dot_panel(ax, series, limits, ticks, title, bottom):
    ax.set_xscale("log")
    ax.set(xlim=limits, ylim=(-.5, len(series)-.5), title=title)
    ax.set_yticks(range(len(series)), [label for label, _, _, _ in series])
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.tick_params(axis="y", length=0, pad=5)
    ax.grid(axis="x", linestyle=":", color="#CECECE", linewidth=.55)
    ax.axvline(5, color="#303030", linestyle="--", linewidth=.8, zorder=2)
    for i, (_, color, marker, values) in enumerate(series):
        jitter = np.linspace(-.24, .24, len(values))
        ax.plot(values, i+jitter, marker, linestyle="none", markersize=3.5,
                color=color, markeredgewidth=.55)
    ax.set_ylim(len(series)-.5, -.5)
    if bottom:
        ax.set_xlabel("含水率场相对误差（%）")


def error_plots(summary, expanded):
    outcome = summary["outcomes"]
    rows = dict(outcome["nominal"]["case_rows"])
    for method, _, _, _ in METHODS:
        original = (expanded["budget_comparison"][method]["cases_2x"]
                    if method in ("strong", "march") else rows[method])
        rows[method] = original+expanded["additional_12"][method]["cases"]
    fig, axs = plt.subplots(2, 2, figsize=(164/25.4, 108/25.4), layout="constrained")
    labels = ("同工况续算", "跨工况预测")
    for row, (key, title) in enumerate(zip(("A18_C", "B18_C"), labels)):
        controls = [(label, color, marker,
                     [item["relative_pct"][key] for item in rows[method]])
                    for method, label, color, marker in METHODS]
        stresses = [(label, color, marker,
                     [row["relative_pct"][key] for row in outcome[s]["case_rows"]["full"]])
                    for s, label, color, marker in STRESSES]
        ticks = [.1, .5, 1, 5]
        left_min = min(val for _, _, _, vals in controls for val in vals)
        assert left_min>0 and all(val < 230 for _, _, _, vals in controls for val in vals)
        assert all(.02 < val < 11 for _, _, _, vals in stresses for val in vals)
        labeled_dot_panel(axs[row, 0], controls, (min(.02,left_min*.75), 230), ticks+[20, 100],
                          f"（{'ac'[row]}）方法对照 · {title}", row == 1)
        labeled_dot_panel(axs[row, 1], stresses, (.02, 11), ticks+[10],
                          f"（{'bd'[row]}）扰动试验 · {title}", row == 1)
    fig.savefig(PLOTS/"v23_errors.pdf")
    plt.close(fig)


def paired_plots(study):
    fig, axs = plt.subplots(1, 2, figsize=(164/25.4, 65/25.4), layout="constrained")
    indices = np.array(study["cases"])
    keys = ("hm", "B18_C")
    titles = ("（a）表面传质倍率误差", "（b）跨工况预测的含水率场误差")
    for ax, key, title in zip(axs, keys, titles):
        ax.axhline(0, color="#444444", lw=.9, linestyle="--")
        for level, label, offset, marker, color in (("nominal", "基准噪声", -.12, "o", "#1B628C"),
                                                    ("noise_3x", "三倍噪声", .12, "^", "#9A4513")):
            score = study["outcomes"][level]["full"]
            pairs = zip(score["rows_switch"], score["rows_constant"], strict=True)
            difference = [a["relative_pct"][key]-b["relative_pct"][key] for a, b in pairs]
            ax.plot(indices+offset, difference, linestyle="none", marker=marker, color=color,
                    markersize=4, label=label)
        ax.set(title=title, xlabel="原试验工况编号", ylabel="切换减恒湿（百分点）")
        ax.set_xticks(indices[::2])
        ax.legend(frameon=False, fontsize=7)
    fig.savefig(PLOTS/"v23_humidity_pairs.pdf")
    plt.close(fig)


def main():
    summary = json.loads(SUMMARY.read_bytes())
    assert summary["verification"] == "passed" and len(summary["cases"]) == 12
    expanded = json.loads(EXPANDED.read_bytes())
    paired = json.loads(PAIRED.read_bytes())
    assert paired["verification"] == "passed" and len(paired["cases"]) == 12
    PLOTS.mkdir(exist_ok=True)
    with plt.rc_context(style()):
        error_plots(summary, expanded)
        paired_plots(paired)
    tracked = [SUMMARY, EXPANDED, PAIRED, Path(__file__), *sorted(PLOTS.glob("v23_*.pdf"))]
    metadata = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked}
    (PLOTS/"provenance.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
