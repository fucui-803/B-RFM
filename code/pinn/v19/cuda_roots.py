"""Fused CUDA forward iterations for the two scalar implicit PINN layers."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["size", "ambient"])
def solve_mass(start, removal, value, output, size,
               ambient, kappa: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0)*block+tl.arange(0, block)
    x0 = tl.load(start)
    q = tl.load(removal+i, i < size, other=0.)
    goal = tl.load(value+i, i < size, other=0.)
    a = tl.sqrt(ambient)
    lo, hi = x0-q/a, x0
    x = x0-q/tl.sqrt(ambient+kappa*tl.exp(x0))
    for _ in tl.static_range(6):
        y = tl.sqrt(ambient+kappa*tl.exp(x))
        r = 2*y+a*(tl.log(kappa)+x-2*tl.log(y+a))-goal
        lo = tl.where(r < 0, x, lo)
        hi = tl.where(r > 0, x, hi)
        nxt = x-r/y
        x = tl.where((nxt >= lo) & (nxt <= hi), nxt, (lo+hi)/2)
    tl.store(output+i, x, i < size)


@triton.jit
def solve_area(log_values, weights, output, n: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, block)
    log_v = tl.load(log_values+i*n+j, j < n, other=-1e10)
    w = tl.load(weights+j, j < n, other=0.)
    w_min = tl.min(tl.where(j < n, w, 1e10))
    peak = tl.max(log_v)
    r0 = peak+tl.log(tl.sum(tl.exp(log_v-peak)))
    bound = -r0/w_min
    lo, hi = tl.minimum(0., bound), tl.maximum(0., bound)
    x = tl.full((), 0., tl.float32)
    for _ in tl.static_range(8):
        v = log_v+x*w
        peak = tl.max(v)
        exp_v = tl.exp(v-peak)
        z = tl.sum(exp_v)
        r = peak+tl.log(z)
        slope = tl.sum(exp_v*w)/z
        lo = tl.where(r < 0, x, lo)
        hi = tl.where(r > 0, x, hi)
        nxt = x-r/slope
        x = tl.where((nxt >= lo) & (nxt <= hi), nxt, (lo+hi)/2)
    tl.store(output+i, x)


def mass_forward(start, removal, value, ambient, kappa):
    with torch.no_grad():
        n = removal.numel()
        out = torch.empty_like(removal)
        solve_mass[(triton.cdiv(n, 128),)](start, removal.contiguous(), value.contiguous(), out,
                                          n, ambient, kappa, 128)
        return out


def area_forward(log_weighted, omega):
    with torch.no_grad():
        rows, n = log_weighted.shape
        out = torch.empty(rows, device=log_weighted.device, dtype=log_weighted.dtype)
        solve_area[(rows,)](log_weighted.contiguous(), omega.contiguous(), out, n,
                            triton.next_power_of_2(n), num_warps=1)
        return out
