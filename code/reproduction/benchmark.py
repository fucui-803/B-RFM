"""Assess exact stage tangents and short restart steps using the same cases and PDE."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from exact_tangent import jacobian as exact_jacobian
from run_gradient_probe import finite_volume_observables, fixed_feature_observables
from sparse_fv_reference import simulate as sparse_reference
from v19.references import simulate as solve_finite_volume, write_json
from v20 import stepper as model


SECONDS = np.array([15,30,60,120,300], dtype=float)
PLANS = {
    "original": (),
    "exact": (),
    "restart_2s": (2,4,8),
    "restart_1s": (1,2,4,8),
    "restart_0p5s": (.5,1,2,4,8),
    "restart_0p25s": (.25,.5,1,2,4,8),
    "restart_dense": (.25,.5,1,1.5,2.25,3.5,5,7,10,12.5),
    "restart_2s_reuse": (2,4,8),
    "restart_2s_long035": (2,4,8,22.5),
    "restart_2s_long045": (2,4,8,22.5),
    "restart_2s_long055": (2,4,8,22.5),
}
LONG_STEPS_H = {"restart_2s_long035": .35, "restart_2s_long045": .45, "restart_2s_long055": .55}


def error(value, truth):
    return float(100 * np.linalg.norm(value-truth)/np.linalg.norm(truth))


def compare(observed, reference, gradient_name):
    values = observed[gradient_name]
    truth = reference["gradient_cubic"]
    return dict(
        grad_pct=error(values, truth),
        grad_each_pct=[error(a,b) for a,b in zip(values,truth)],
        layer_pct=error(observed["moisture"], reference["moisture"]),
    )


def analytic_equivalence(case, beta, settings, network, old, eq):
    step = model.ImplicitStep(network, case, beta, eq, old, settings.first_step_h)
    weights = network.guess(old, case["C0"])
    perturbed = weights + .001*np.sin(np.arange(weights.size).reshape(weights.shape))
    estimate = step.jacobian(perturbed)
    exact = exact_jacobian(step, perturbed)
    return float(np.linalg.norm(exact-estimate)/np.linalg.norm(estimate))


def observe_feature(case, beta, times, settings, network, short_steps, use_exact, reuse=False):
    stats = dict(tangent_builds=0, tangent_reuses=0, tangent_fallbacks=0)

    class TangentStep(model.ImplicitStep):
        def jacobian(self, weights):
            stats["tangent_builds"] += 1
            return exact_jacobian(self, weights)

    class ReusingTangentStep(TangentStep):
        def train(self, settings):
            self._jacobian = None
            self._weight_at_jacobian = None
            self._previous_norm = np.inf
            self._reuse_allowed = True
            self._last_norm = np.inf
            self._did_reuse = False
            result = super().train(settings)
            # A stalled chord iteration is restarted with a fresh exact tangent.
            if self._did_reuse and (result is None or result[1]["residual"] > settings.residual_limit/100):
                self._reuse_allowed = False
                stats["tangent_fallbacks"] += 1
                result = super().train(settings)
            return result

        def evaluate(self, weights, guard=False):
            residual = super().evaluate(weights, guard)
            if guard and residual is not None:
                self._last_norm = np.linalg.norm(residual)
            return residual

        def jacobian(self, weights):
            decreasing = self._last_norm <= .35*self._previous_norm
            self._previous_norm = self._last_norm
            if (self._reuse_allowed and self._jacobian is not None and decreasing
                    and np.max(np.abs(weights-self._weight_at_jacobian)) < .02):
                self._did_reuse = True
                stats["tangent_reuses"] += 1
                return self._jacobian
            self._jacobian = super().jacobian(weights)
            self._weight_at_jacobian = weights.copy()
            return self._jacobian

    step = model.ImplicitStep
    if use_exact:
        step = ReusingTangentStep if reuse else TangentStep
    requested = np.unique(np.r_[times, case["switch"] + np.array(short_steps)/3600])
    start = time.process_time()
    with patch.object(model, "ImplicitStep", step):
        computed = fixed_feature_observables(case, beta, requested, settings, network)
    cpu = time.process_time() - start
    indices = np.searchsorted(requested, times)
    assert np.array_equal(requested[indices], times)
    for quantity in ("gradient", "moisture", "radius"):
        computed[quantity] = computed[quantity][indices]
    computed.update(stats)
    return computed, cpu


def run_case(job):
    data, references, index, batch, plans, measure_fv = job
    stem = f"case_{index:03d}"
    public = json.loads((data/"public"/f"{stem}.json").read_text(encoding="utf8"))
    with np.load(data/"private"/f"{stem}.npz") as private:
        beta = private["beta"].copy()
    case = public["source" if batch == "A" else "transfer"]
    reference_record = json.loads((references/f"{stem}_{batch}.json").read_text(encoding="utf8"))
    assert case == reference_record["case"] and np.array_equal(beta,reference_record["beta"])
    assert reference_record["reference_pass"]
    times = case["switch"] + SECONDS/3600
    states, mean_error = sparse_reference(case, beta, times, 1025, (3e-10,5))
    reference = finite_volume_observables(case, beta, states, 1025)
    assert mean_error < 1e-8
    assert error(reference["gradient_cubic"],np.array(reference_record["reference_gradient"])) < 1e-7
    settings = model.Settings()
    network = model.RadialNetwork(settings)
    initial = network.initial(case["T0"], case["C0"])
    jacobian_check = [analytic_equivalence(case,beta,settings,network,initial,eq) for eq in case["eq"]]
    pre_switch, _, _ = model.integrate(case,beta,[case["switch"]],settings,network)
    jacobian_check.append(analytic_equivalence(case,beta,settings,network,pre_switch[-1],case["eq"][1]))
    assert max(jacobian_check) < 5e-11, jacobian_check

    results = {}
    if measure_fv:
        for nodes in (65, 97, 129, 257):
            start = time.process_time()
            states = solve_finite_volume(case, beta, times, nodes)
            observed = finite_volume_observables(case, beta, states, nodes)
            elapsed = time.process_time() - start
            results[f"fv{nodes}"] = dict(compare(observed,reference,"gradient_cubic"),
                                        cpu_s=elapsed,
                                        flux_grad_pct=error(observed["gradient_flux"],
                                                            reference["gradient_cubic"]))
    original = None
    order = plans[:]
    if index % 2:
        order.reverse()
    for name in order:
        plan_settings = settings if name not in LONG_STEPS_H else replace(settings,max_step_h=LONG_STEPS_H[name])
        computed,cpu = observe_feature(case,beta,times,plan_settings,network,PLANS[name],name!="original",
                                       reuse=name=="restart_2s_reuse" or name in LONG_STEPS_H)
        results[name] = dict(compare(computed,reference,"gradient"),cpu_s=cpu,steps=computed["steps"],
                             max_mass_gap=computed["max_mass_gap"],
                             max_robin_gap=computed["max_robin_gap"],retries=computed["retries"],
                             gradient_values=computed["gradient"].tolist(),
                             tangent_builds=computed["tangent_builds"],
                             tangent_reuses=computed["tangent_reuses"],
                             tangent_fallbacks=computed["tangent_fallbacks"])
        if name == "original":
            original = computed
    if original is not None and "exact" in results:
        gradient_change = error(np.array(results["exact"]["gradient_values"]), original["gradient"])
        results["exact"]["change_from_original_pct"] = gradient_change
        assert gradient_change < 1e-4, gradient_change
    return dict(case=index,batch=batch,drop=public["strata"][f"drop_{batch}"],
                jacobian_relative_difference=jacobian_check, results=results)


def aggregate(rows):
    output = {}
    for name in rows[0]["results"]:
        values = [row["results"][name] for row in rows]
        grad = np.array([row["grad_pct"] for row in values])
        layer = np.array([row["layer_pct"] for row in values])
        cpu = np.array([row["cpu_s"] for row in values])
        output[name] = dict(gradient_mean_pct=float(grad.mean()),gradient_median_pct=float(np.median(grad)),
                            gradient_max_pct=float(grad.max()),layer_median_pct=float(np.median(layer)),
                            median_cpu_s=float(np.median(cpu)),
                            early_gradient_median_pct=float(np.median([row["grad_each_pct"][0] for row in values])),
                            gradient_below_0p05_pct=int(np.sum(grad < .05)),
                            gradient_below_0p02_pct=int(np.sum(grad < .02)),
                            gradient_below_0p01_pct=int(np.sum(grad < .01)))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cases",nargs="+",type=int,required=True)
    parser.add_argument("--batches",nargs="+",choices=["A","B"],default=["A","B"])
    parser.add_argument("--plans",nargs="+",choices=list(PLANS),default=list(PLANS))
    parser.add_argument("--measure-fv",action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    jobs = [(args.inputs,args.reference,n,b,args.plans,args.measure_fv)
            for n in args.cases for b in args.batches]
    with ProcessPoolExecutor(min(6,len(jobs))) as pool:
        rows = []
        for record in pool.map(run_case,jobs):
            rows.append(record)
            print(record["case"],record["batch"],{
                key: (round(value["grad_pct"],6),round(value["cpu_s"],4))
                for key,value in record["results"].items()},flush=True)
    stats = aggregate(rows)
    write_json(args.output,dict(rows=rows,statistics=stats))
    print(json.dumps(stats),flush=True)


if __name__ == "__main__":
    main()
