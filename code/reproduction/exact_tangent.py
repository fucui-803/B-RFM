"""Analytical Jacobian for the existing double-hard Radau stage residual."""

import numpy as np

from v20 import stepper as model


def coefficient_tangents(step, temperature, moisture, radius, ft, fc, mean, g):
    net = step.net
    split = len(net.temperature_indices)
    seeds = net.offsets.transpose(1, 0, 2)
    shape = (2, len(net.offsets), net.size)
    temperature_tangent = np.zeros(shape)
    moisture_tangent = np.zeros(shape)
    temperature_tangent[:, :, net.temperature_indices] = 20 * seeds[:, :, :split]
    moisture_tangent[:, :, net.moisture_indices] = step.cscale * seeds[:, :, split:]
    ts = temperature[:, -1]
    cs = moisture[:, -1]
    delta_ts = temperature_tangent[:, :, -1]
    delta_cs = moisture_tangent[:, :, -1]

    delta_g = -step.dt * step.mass_rate * (model.RADAU @ delta_cs)
    delta_mean = (2 / (3 * model.KAPPA)) * g[:, None]**(-1/3) * delta_g
    delta_radius = (0.5 * model.KAPPA * radius / (1 + model.KAPPA * mean))[:, None] * delta_mean
    density = model.RHO_D0 * (step.refr / radius)**2
    evaporation_slope = model.LATENT * density * step.hm
    delta_fc = -step.hm * (radius[:, None] * delta_cs + (cs-step.eq)[:, None] * delta_radius)
    heat_radius_slope = model.H_T * (ts-step.case["Ta"]) - evaporation_slope * (cs-step.eq)
    delta_ft = -heat_radius_slope[:, None] * delta_radius
    delta_ft -= radius[:, None] * (model.H_T * delta_ts + evaporation_slope[:, None] * delta_cs)

    _, k, d, capacity_c = model.material(ts, cs, step.beta[0])
    delta_k = (.20 / (1 + cs)**2)[:, None] * delta_cs
    delta_d = d[:, None] * ((.30 / cs**2)[:, None] * delta_cs
                            + (3850 / (ts + 273.15)**2)[:, None] * delta_ts)
    temperature_tangent[:, :, -2] = delta_ts - (
        delta_ft - (ft/k)[:, None] * delta_k) / (net.slope_factor * k[:, None])
    moisture_tangent[:, :, -2] = delta_cs - (
        delta_fc - (fc/d)[:, None] * delta_d) / (net.slope_factor * d[:, None])
    moisture_tangent += (delta_mean - moisture_tangent @ net.mean_w)[:, :, None] * net.recenter
    return (temperature_tangent, moisture_tangent, delta_radius,
            delta_ft, delta_fc, capacity_c[:, None] * delta_cs)


def jacobian(step, weights):
    net = step.net
    ct, cc, radius, cap_s, ft, fc, mean, g = step.shaped(weights)
    dct, dcc, dradius, dft, dfc, dcap_s = coefficient_tangents(
        step, ct, cc, radius, ft, fc, mean, g)
    dct, dcc = dct.transpose(0,2,1), dcc.transpose(0,2,1)

    t, c = ct @ net.phi.T, cc @ net.phi.T
    tz, cz = ct @ net.dphi.T, cc @ net.dphi.T
    cap, k, d, cap_c = model.material(t, c, step.beta[0])
    cap_cc = (180 * 2150 / (1+c)**2) - (2 * 2150 * (760+90*c) / (1+c)**3)
    radius_weight = 2 * net.z
    heat_coefficient = radius_weight * k / cap
    heat_coefficient_c = (radius_weight * .20/(1+c)**2 - heat_coefficient*cap_c) / cap
    cap_ratio = cap_c / cap
    cap_ratio_c = (cap_cc - cap_ratio*cap_c) / cap
    cap_gradient_ratio = cap_ratio * cz
    heat_flux_over_cap = heat_coefficient * tz
    diffusion_coefficient = radius_weight * d
    moisture_flux = diffusion_coefficient * cz
    bt, dbt, at = net.pair_t
    bc, dbc, ac = net.pair_c
    surface_heat = ft / cap_s
    d_surface_heat = (dft - surface_heat[:, None] * dcap_s) / cap_s[:, None]
    heat_tests = -dbt + bt * cap_gradient_ratio[:, None, :]
    temperature_weak = surface_heat[:, None] * at + np.einsum("ik,ijk->ij", heat_flux_over_cap, heat_tests)
    moisture_weak = fc[:, None] * ac - moisture_flux @ dbc.T

    # Project onto the weak tests before propagating the stage-coefficient tangents.
    tt = (heat_tests * heat_coefficient[:, None, :]) @ net.dphi
    tc = (heat_tests * (heat_coefficient_c*tz)[:, None, :]
          + bt * (heat_flux_over_cap*cap_ratio_c*cz)[:, None, :]) @ net.phi
    tc += (bt * (heat_flux_over_cap*cap_ratio)[:, None, :]) @ net.dphi
    ct_map = (-dbc * (moisture_flux*3850/(t+273.15)**2)[:, None, :]) @ net.phi
    cc_map = (-dbc * (moisture_flux*.30/c**2)[:, None, :]) @ net.phi
    cc_map -= (dbc * diffusion_coefficient[:, None, :]) @ net.dphi
    d_temperature_weak = tt @ dct + tc @ dcc + at[None, :, None] * d_surface_heat[:, None, :]
    d_moisture_weak = ct_map @ dct + cc_map @ dcc + ac[None, :, None] * dfc[:, None, :]

    inverse_radius = 7200 / radius**2
    d_inverse_radius = -2 * inverse_radius[:, None] * dradius / radius[:, None]
    d_ft = inverse_radius[:, None, None] * d_temperature_weak
    d_ft += d_inverse_radius[:, None, :] * temperature_weak[:, :, None]
    d_fc = inverse_radius[:, None, None] * d_moisture_weak
    d_fc += d_inverse_radius[:, None, :] * moisture_weak[:, :, None]
    radau_tangent_t = np.einsum("ij,jkw->ikw", model.RADAU, d_ft)
    radau_tangent_c = np.einsum("ij,jkw->ikw", model.RADAU, d_fc)
    residual_t = ((bt @ net.phi) @ dct - step.dt * radau_tangent_t) / 20
    residual_c = ((bc @ net.phi) @ dcc - step.dt * radau_tangent_c) / step.cscale
    return np.concatenate((residual_t, residual_c), axis=1).reshape(-1, len(net.offsets))
