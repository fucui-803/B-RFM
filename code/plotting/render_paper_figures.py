"""Regenerate the manuscript's six numerical figures from the archived data."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ARCHIVE = PROJECT / "data"


def load_plot_module(path):
    spec = spec_from_file_location(path.stem, HERE / path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, required=True, help="Path to a CJK font file")
    parser.add_argument("--output", type=Path, default=PROJECT / "reproduced" / "figures")
    args = parser.parse_args()
    if not args.font.is_file():
        parser.error("--font must point to an existing font file")
    args.output.mkdir(parents=True, exist_ok=True)

    data = ARCHIVE / "results" / "unified_reference_20261207"
    split = load_plot_module(Path("split_case_errors_20261207/plot_split_errors.py"))
    split.DATA = data
    split.PLOTS = args.output
    split.original.FONT = args.font
    split.main()

    baseline = split.original
    baseline.PLOTS = args.output
    updated = load_plot_module(Path("unified_reference_20261207/plot_updated_results.py"))
    updated.DATA = data
    updated.PLOTS = args.output
    with baseline.plt.rc_context(baseline.style()):
        humidity = updated.read("humidity_summary.json")
        assert humidity["cases"] == list(range(64, 76))
        humidity["cases"] = list(range(1, 13))
        baseline.paired_plots(humidity)
        updated.profiles()

    moisture = load_plot_module(Path("two_case_moisture_figures_20261207/plot_moisture_figures.py"))
    moisture.FIGURES = args.output
    moisture.CHINESE = moisture.font_manager.FontProperties(fname=args.font)
    cross_sections = (
        ARCHIVE / "results/post_switch_gradient_20261206/moisture_figures_20261207/cross_section_fields.npz"
    )
    with np.load(cross_sections) as archive:
        moisture.cross_sections(archive)
    with np.load(data / "near_surface_gradients.npz") as archive:
        moisture.near_surface(archive)


if __name__ == "__main__":
    main()
