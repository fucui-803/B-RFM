"""Frozen metrics, cases and perturbations for the paired numerical study."""

import numpy as np

from v19.references import SCORING_TIMES


INDEX = "case_{:03d}.{}"
CASES = tuple(range(64, 76))
SCENARIOS = ("nominal", "noise_3x", "boundary_bias")
EVENT_OFFSETS = (.25, .50)
SHELL_RADIUS = .85
BOUNDARY_OFFSETS = (.012, -.012)


def evaluation_times(case):
    return np.unique(np.r_[SCORING_TIMES, case["switch"]+np.asarray(EVENT_OFFSETS)])
