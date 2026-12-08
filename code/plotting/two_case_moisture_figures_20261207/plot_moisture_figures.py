"""Render the manuscript figures from the archived experiment arrays."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt, ticker
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle
import numpy as np
from scipy.interpolate import PchipInterpolator


ROOT = Path(__file__).parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
CHINESE = font_manager.FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc")
plt.rcParams.update({
    "pdf.fonttype": 42,
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10,
    "axes.linewidth": .65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "savefig.facecolor": "white",
})


def export(fig, name):
    for extension in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{extension}", dpi=450, bbox_inches="tight", pad_inches=.07)
    plt.close(fig)


def cross_sections(data):
    hours = data["hours"]
    field = data["moisture"]
    radii = data["radius_mm"]
    xi = data["xi"]
    assert field.shape == (2, 3, len(xi))
    assert np.isfinite(field).all() and np.all(np.diff(radii, axis=1) < 0)
    size_mm = 2 * np.ceil(radii.max() / 2)
    pixels = np.linspace(-size_mm, size_mm, 650, endpoint=False) + size_mm / 650
    radial_distance = np.hypot(pixels[:, None], pixels[None, :])
    contour_range = (np.floor(5 * field.min()) / 5, np.ceil(5 * field.max()) / 5)

    fig = plt.figure(figsize=(7.05, 4.05))
    layout = GridSpec(
        2, 4, left=.105, right=.89, bottom=.13, top=.92,
        width_ratios=[1, 1, 1, .08], wspace=.16, hspace=.12,
    )
    for row, row_label in enumerate(("同工况（A）", "跨工况（B）")):
        for col, hour in enumerate(hours):
            ax = fig.add_subplot(layout[row, col])
            radius = radii[row, col]
            radial_field = PchipInterpolator(xi, field[row, col])
            extent = (-size_mm, size_mm, -size_mm, size_mm)
            image = ax.imshow(
                radial_field(np.minimum(radial_distance / radius, 1)),
                extent=extent, origin="lower", cmap="viridis",
                vmin=contour_range[0], vmax=contour_range[1], interpolation="nearest",
            )
            outline = Circle((0, 0), radius, fill=False, lw=.55, ec="#354551")
            ax.add_patch(outline)
            image.set_clip_path(outline)
            ax.set(xlim=extent[:2], ylim=extent[2:], aspect="equal",
                   xticks=(-15, 0, 15), yticks=(-15, 0, 15))
            ax.tick_params(axis="x", labelbottom=(row == 1), bottom=(row == 1))
            ax.tick_params(axis="y", labelleft=(col == 0), left=(col == 0))
            ax.spines["left"].set_visible(col == 0)
            ax.spines["bottom"].set_visible(row == 1)
            if row == 0:
                ax.set_title(f"{hour} h", pad=4)
            if col == 0:
                ax.set_ylabel(row_label + "\n$y$ (mm)", fontproperties=CHINESE, labelpad=3)
    axis = fig.add_subplot(layout[:, 3])
    colorbar = fig.colorbar(image, cax=axis, ticks=[0, .5, 1, 1.5, 2, 2.5])
    colorbar.set_label(r"含水率 $C$ ($\mathrm{kg\,kg^{-1}}$)", fontproperties=CHINESE)
    fig.text(.465, .029, "$x$ (mm)", ha="center", va="bottom", fontsize=9.5)
    export(fig, "case1_moisture_cross_sections")


def near_surface(data):
    seconds = data["seconds"]
    depth = data["depth_mm"]
    reference = data["gradient_ref"] / 1000
    feature = data["gradient_feature"] / 1000
    fv129 = data["gradient_fv129"] / 1000
    assert reference.shape == feature.shape == fv129.shape == (5, 32)
    assert np.isfinite([reference, feature, fv129]).all()
    for values, recorded_pct in zip((feature, fv129), data["error_pct"]):
        np.testing.assert_allclose(100 * np.linalg.norm(values - reference) / np.linalg.norm(reference),
                                   recorded_pct)

    fig, axes = plt.subplots(2, 3, figsize=(7.25, 4.0), sharex=True, sharey="row")
    fig.subplots_adjust(left=.143, right=.976, bottom=.15, top=.81, wspace=.14, hspace=.23)
    feature_style = dict(color="#1264a3", lw=1.25, marker="o", ms=3.1,
                         mfc="white", mew=.8, markevery=(0, 6))
    fv_style = dict(color="#a94708", lw=1.25, ls=(0, (5, 2)), marker="s", ms=2.7,
                    mfc="white", mew=.8, markevery=(3, 6))
    reference_style = dict(color="#333333", lw=1.05, ls=(0, (1.3, 2)), zorder=4)
    time_indices = np.flatnonzero(np.isin(seconds, [15, 60, 300]))
    tick_values = [.025, .05, .10, .20, .50]
    for col, index in enumerate(time_indices):
        gradient_ax, error_ax = axes[:, col]
        gradient_ax.set_title(f"{seconds[index]:g} s", pad=6)
        gradient_ax.plot(depth, feature[index], **feature_style)
        gradient_ax.plot(depth, fv129[index], **fv_style)
        gradient_ax.plot(depth, reference[index], **reference_style)
        error_ax.axhline(0, color="#666666", lw=.8, zorder=1)
        error_ax.plot(depth, 1e4 * (feature[index] - reference[index]), **feature_style)
        error_ax.plot(depth, 1e4 * (fv129[index] - reference[index]), **fv_style)
        for ax in (gradient_ax, error_ax):
            ax.set_xscale("log")
            ax.set_xlim(.023, .54)
            ax.xaxis.set_major_locator(ticker.FixedLocator(tick_values))
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f"{value:g}"))
            ax.xaxis.set_minor_locator(ticker.NullLocator())
            ax.grid(axis="y", color="#dfE4e7", linewidth=.6)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", left=(col == 0), labelleft=(col == 0))
            ax.spines["left"].set_visible(col == 0)
        gradient_ax.set_ylim(-.545, -.415)
        gradient_ax.set_yticks([-.52, -.48, -.44])
        error_ax.set_ylim(-1.0, 2.0)
        error_ax.set_yticks([-1, 0, 1, 2])
    axes[0, 0].set_ylabel("径向梯度 $g$\n" + r"($\mathrm{kg\,kg^{-1}\,mm^{-1}}$)",
                          fontproperties=CHINESE, labelpad=6)
    axes[1, 0].set_ylabel("梯度误差 $g-g_{\\mathrm{ref}}$\n"
                          + r"($10^{-4}\,\mathrm{kg\,kg^{-1}\,mm^{-1}}$)",
                          fontproperties=CHINESE, labelpad=6)
    fig.text(.555, .035, "距瞬时表面的深度 (mm)", ha="center", fontproperties=CHINESE)
    feature_line, fv_line, ref_line = axes[0, 0].lines
    fig.legend(
        (ref_line, feature_line, fv_line), ("1025 节点参考解", "本文方法", "129 节点有限体积＋重建"),
        loc="upper center", bbox_to_anchor=(.55, .985), ncol=3,
        prop=CHINESE.copy(), frameon=False, handlelength=2.6, columnspacing=1.8,
    )
    export(fig, "case2_near_surface_gradient")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    with np.load(DATA / "cross_section_fields.npz") as archive:
        cross_sections(archive)
    with np.load(DATA / "near_surface_gradients.npz") as archive:
        near_surface(archive)
