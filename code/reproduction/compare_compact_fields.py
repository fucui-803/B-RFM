"""Test compact continuous outputs at a common payload and compare with native FV."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
from scipy.linalg import null_space

import run_gradient_probe as previous
from benchmark import observe_feature, PLANS, SECONDS
from sparse_fv_reference import simulate as sparse_reference
from v19.references import simulate, write_json
from v20 import stepper as model
from v15.graded_physics import C_REF, H_M, H_T, KAPPA, LATENT, RHO_D0, grid


DEPTH_MM = np.array([0.05, 0.15, 0.50])
OUTER_DEPTH_MM = np.linspace(0, .50, 41)
DENSE_DEPTH_MM = np.geomspace(.025,.50,32)
CHECK_XI = np.linspace(0,1,101)
CHECK_FACES = np.r_[0.,.5*(CHECK_XI[:-1]+CHECK_XI[1:]),1.]
CHECK_WEIGHTS = np.sqrt(np.diff(CHECK_FACES**2))


def radius(case, mean):
    return case["Rref"] * np.sqrt((1+KAPPA*mean)/(1+KAPPA*C_REF))


def imposed_fluxes(case, beta, r, ts, cs):
    hm = H_M * np.exp(beta[1])
    density = RHO_D0 * (case["Rref"]/r)**2
    return np.array([-r * (H_T*(ts-case["Ta"]) + LATENT*density*hm*(cs-case["eq"][1])),
                     -r * hm * (cs-case["eq"][1])])


def fv_snapshot(case, beta, n, state):
    xi, _, weights = grid(n)
    temperature, moisture = state.reshape(2,n)
    mean = float(weights@moisture)
    r = radius(case, mean)
    ts, cs = temperature[-1], moisture[-1]
    _, ks, ds, _ = model.material(ts, cs, beta[0])
    flux = imposed_fluxes(case,beta,r,ts,cs)
    slopes = flux/np.array([ks,ds])
    field = CubicSpline(xi, np.stack((temperature,moisture),axis=1),
                        bc_type=((1,np.zeros(2)),(1,slopes)))
    return field, r, mean, ts, cs, slopes


class CompactProjection:
    """Precomputed weighted projection with exact mean and surface traces."""

    def __init__(self, network, derivative_length, near_weight=1.):
        self.net = network
        self.xi = np.sqrt(network.z)
        self.length = derivative_length
        self.weight = np.sqrt(network.weight * np.where(self.xi >= .95,near_weight,1.))
        derivative = 2*self.xi[:,None]*network.dphi
        self.design = np.vstack((self.weight[:,None]*network.phi,
                                 derivative_length*self.weight[:,None]*derivative))
        interior = self.design[:,:-2]
        self.null_basis = null_space(network.mean_w[None,:-2])
        self.fit_temperature = np.linalg.pinv(interior)
        self.fit_moisture = np.linalg.pinv(interior@self.null_basis)

    def fit(self, field, mean, ts, cs, slopes):
        samples = field(self.xi)
        derivatives = field(self.xi,1)
        target = np.vstack((self.weight[:,None]*samples, self.length*self.weight[:,None]*derivatives))
        boundary = np.zeros((self.net.size,2))
        boundary[-1] = (ts,cs)
        boundary[-2] = boundary[-1] - slopes/self.net.slope_factor
        boundary[:,1] += (mean-self.net.mean_w@boundary[:,1])*self.net.recenter
        remaining = target-self.design@boundary
        boundary[:-2,0] += self.fit_temperature@remaining[:,0]
        boundary[:-2,1] += self.null_basis@(self.fit_moisture@remaining[:,1])
        return boundary.T


def feature_field(network, state):
    def evaluate(xi, derivative=0):
        xi = np.asarray(xi)
        if derivative == 0:
            return network.basis(xi**2) @ state.T
        return (2*xi[...,None]*network.gradient(xi**2)) @ state.T
    return evaluate


def area_quadrature_from_grid(nodes):
    x, _ = leggauss(3)
    _, w = leggauss(3)
    left,right = nodes[:-1],nodes[1:]
    points = .5*(left+right)[:,None] + .5*(right-left)[:,None]*x
    weights = (right-left)[:,None]*w*points
    return points.ravel(), weights.ravel()


def observe(case, beta, field, r, mean, points, weights):
    near = 1-OUTER_DEPTH_MM/(1000*r)
    probes = 1-DEPTH_MM/(1000*r)
    state = field(1.)
    flux = imposed_fluxes(case,beta,r,*state)
    _, k, d, _ = model.material(state[0],state[1],beta[0])
    model_flux = field(1.,1)*np.array([k,d])
    g_mean = abs(weights@field(points)[:,1]-mean)/case["C0"]
    g_robin = np.max(np.abs(model_flux-flux)/
                    np.array([case["Rref"]*H_T*20,case["Rref"]*H_M*case["C0"]]))
    dense_gradient = field(1-DENSE_DEPTH_MM/(1000*r),1)[:,1]/r
    return (field(CHECK_XI),field(near)[:,1],field(probes,1)[:,1]/r,g_mean,g_robin,dense_gradient)


def relative(value, reference, offset=0.):
    value, reference = np.array(value),np.array(reference)
    return float(100*np.linalg.norm(value-reference)/np.linalg.norm(reference+offset))


def measure(records, reference):
    fields, layer, gradient, masses, fluxes, dense_gradient = zip(*records)
    fields_ref, layer_ref, gradient_ref = zip(*[row[:3] for row in reference])
    fields, fields_ref = np.array(fields),np.array(fields_ref)
    return dict(
        full_moisture_pct=relative(fields[:,:,1]*CHECK_WEIGHTS,fields_ref[:,:,1]*CHECK_WEIGHTS),
        full_temperature_pct=relative(fields[:,:,0]*CHECK_WEIGHTS,(fields_ref[:,:,0])*CHECK_WEIGHTS,
                                      273.15*CHECK_WEIGHTS),
        layer_pct=relative(layer,layer_ref),
        gradient_pct=relative(gradient,gradient_ref),
        dense_gradient_pct=relative(dense_gradient,[r[5] for r in reference]),
        mean_gap=float(max(masses)),
        robin_gap=float(max(fluxes)),
    )


def fv_series(case, beta, states, nodes, projections):
    raw = []
    compressed = {name: [] for name in projections}
    cpu = dict.fromkeys(projections,0.)
    xi, _, _ = grid(nodes)
    quadrature_xi,quadrature_weights = area_quadrature_from_grid(xi)
    raw_cpu = 0.
    shared_cpu = 0.
    for state in states:
        start = time.process_time()
        interpolation,r,mean,ts,cs,slopes = fv_snapshot(case,beta,nodes,state)
        shared_cpu += time.process_time()-start
        start = time.process_time()
        raw.append(observe(case,beta,interpolation,r,mean,quadrature_xi,quadrature_weights))
        raw_cpu += time.process_time()-start
        for name, projector in projections.items():
            start = time.process_time()
            coefficients = projector.fit(interpolation,mean,ts,cs,slopes)
            field = feature_field(projector.net,coefficients)
            compressed[name].append(observe(case,beta,field,r,mean,np.sqrt(projector.net.z),projector.net.weight))
            cpu[name] += time.process_time()-start
    return raw,shared_cpu+raw_cpu,compressed,{name:elapsed+shared_cpu for name,elapsed in cpu.items()}


def feature_series(case, beta, times, net):
    captured = {}
    integrate = previous.integrate
    def collect(case, beta, requested, settings, network):
        result = integrate(case,beta,requested,settings,network)
        captured.update(states=result[0],times=requested)
        return result
    settings = replace(model.Settings(),max_step_h=.35)
    start = time.process_time()
    with patch.object(previous,"integrate",collect):
        observe_feature(case,beta,times,settings,net,PLANS["restart_2s_long035"],True,reuse=True)
    snapshots = captured["states"][np.searchsorted(captured["times"],times)]
    records = []
    quadrature_xi = np.sqrt(net.z)
    for state in snapshots:
        mean = float(net.mean_w@state[1])
        r = radius(case,mean)
        records.append(observe(case,beta,feature_field(net,state),r,mean,quadrature_xi,net.weight))
    return records,time.process_time()-start


def run(job):
    inputs, history, index, batch = job
    stem = f"case_{index:03d}"
    case_file = json.loads((inputs/"public"/f"{stem}.json").read_text())
    with np.load(inputs/"private"/f"{stem}.npz") as private:
        beta = private["beta"].copy()
    case = case_file["source" if batch=="A" else "transfer"]
    old = json.loads((history/f"{stem}_{batch}.json").read_text())
    assert old["case"] == case and np.array_equal(old["beta"],beta) and old["reference_pass"]
    times = case["switch"]+SECONDS/3600
    states,mean_invariant = sparse_reference(case,beta,times,1025,(3e-10,5))
    assert mean_invariant < 1e-8
    reference, _, _, _ = fv_series(case,beta,states,1025,{})
    assert relative([r[2] for r in reference],old["reference_gradient"]) < 1e-7
    coarse_states, _ = sparse_reference(case,beta,times,513,(3e-9,10))
    coarse_ref, _, _, _ = fv_series(case,beta,coarse_states,513,{})
    dense_reference_change = relative([r[5] for r in coarse_ref],[r[5] for r in reference])

    network = model.RadialNetwork(model.Settings())
    projections = {"l2":CompactProjection(network,0.),
                   "slope":CompactProjection(network,.01),
                   "near_l2":CompactProjection(network,0.,near_weight=30.),
                   "near_slope":CompactProjection(network,.001,near_weight=30.)}
    features,cpu = feature_series(case,beta,times,network)
    metrics = {"feature":dict(measure(features,reference),payload=52,cpu_s=cpu)}
    for n in (65,97,129,257):
        start = time.process_time()
        states = simulate(case,beta,times,n)
        solver_cpu = time.process_time()-start
        direct,raw_cpu,compact,compact_cpu = fv_series(case,beta,states,n,projections)
        metrics[f"fv{n}_native"] = dict(measure(direct,reference),payload=2*n,cpu_s=solver_cpu+raw_cpu)
        for kind in projections:
            metrics[f"fv{n}_compact_{kind}"] = dict(measure(compact[kind],reference),payload=52,
                                                  cpu_s=solver_cpu+compact_cpu[kind])
    return dict(index=index,batch=batch,drop=case_file["strata"][f"drop_{batch}"],metrics=metrics,
                dense_reference_grid_change_pct=dense_reference_change)


def aggregate(rows):
    stats = {}
    for name in rows[0]["metrics"]:
        values = [row["metrics"][name] for row in rows]
        stats[name] = dict(
            payload=values[0]["payload"],
            median_cpu_s=float(np.median([v["cpu_s"] for v in values])),
            gradient_mean_pct=float(np.mean([v["gradient_pct"] for v in values])),
            gradient_max_pct=max(v["gradient_pct"] for v in values),
            dense_gradient_mean_pct=float(np.mean([v["dense_gradient_pct"] for v in values])),
            dense_gradient_max_pct=max(v["dense_gradient_pct"] for v in values),
            full_moisture_median_pct=float(np.median([v["full_moisture_pct"] for v in values])),
            full_temperature_median_pct=float(np.median([v["full_temperature_pct"] for v in values])),
            layer_median_pct=float(np.median([v["layer_pct"] for v in values])),
            max_mean_gap=max(v["mean_gap"] for v in values),
            max_robin_gap=max(v["robin_gap"] for v in values),
            gradient_below_0p02_pct=sum(v["gradient_pct"]<.02 for v in values),
            gradient_and_physics_pass=sum(
                v["gradient_pct"]<.02 and v["mean_gap"]<1e-8 and v["robin_gap"]<1e-8 for v in values),
            dense_gradient_and_physics_pass=sum(
                v["dense_gradient_pct"]<.02 and v["mean_gap"]<1e-8 and v["robin_gap"]<1e-8 for v in values),
        )
    return stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--history",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cases",nargs="+",type=int,default=list(range(88,100)))
    parser.add_argument("--batches",nargs="+",choices=["A","B"],default=["A","B"])
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    jobs=[(args.inputs,args.history,i,b) for i in args.cases for b in args.batches]
    with ProcessPoolExecutor(min(6,len(jobs))) as pool:
        results=[]
        for record in pool.map(run,jobs):
            results.append(record)
            print(record["index"],record["batch"],
                  {k:round(v["gradient_pct"],7) for k,v in record["metrics"].items()},
                  flush=True)
    summary = aggregate(results)
    write_json(args.output,dict(rows=results,statistics=summary,
                               dense_depth_mm=DENSE_DEPTH_MM.tolist(),
                               dense_reference_grid_change_max_pct=max(
                                   row["dense_reference_grid_change_pct"] for row in results)))
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
