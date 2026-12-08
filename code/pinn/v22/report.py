"""Score the paired budgets and genuinely new conditions only after completion."""

import numpy as np

from v19.references import SEEDS
from v21.protocol import CASES, INDEX
from v21.score import load, paired, score, summarize
from v22.design import NEW_CASES


def result(root, prior):
    data = root/"data"
    old = load(prior/"study_summary.json")["outcomes"]["nominal"]
    boots = np.random.default_rng(34521).integers(len(CASES), size=(20000, len(CASES)))
    budget, extra, combined = {}, {}, {}

    def seeded(group, method, indices):
        rows = [[score(root, data, group, method, i, s) for s in SEEDS] for i in indices]
        best = [min(trials, key=lambda r: r["data_objective"]) for trials in rows]
        return best, rows

    for method in ("strong", "march"):
        doubled, starts = seeded("budget_2x", method, CASES)
        budget[method] = dict(original=summarize(old["case_rows"][method]),
                              doubled=summarize(doubled),
                              paired_2x_minus_1x=paired(old["case_rows"][method], doubled, boots),
                              cases_2x=doubled, starts_2x=starts)
        fresh, fresh_starts = seeded("new_cases", method, NEW_CASES)
        extra[method] = dict(metrics=summarize(fresh), cases=fresh, starts=fresh_starts)
        combined[method] = summarize(doubled+fresh)
    for method in ("full", "fv"):
        fresh = [score(root, data, "new_cases", method, i, None) for i in NEW_CASES]
        extra[method] = dict(metrics=summarize(fresh), cases=fresh)
        combined[method] = summarize(old["case_rows"][method]+fresh)
    new_design = {str(i): load(data/"new_cases"/"public"/INDEX.format(i, "json"))["strata"]
                  for i in NEW_CASES}
    return dict(budget_comparison=budget, additional_12=extra, combined_24=combined,
                prior_indices=CASES, additional_indices=NEW_CASES, new_design=new_design)
