"""Nonlinear radial drying with latent surface heat and homogeneous shrinkage.

Surface-graded finite volumes, x=1-(1-s)^2. All physical times below are HOURS. Temperatures are Celsius, C is kg/kg dry.
The effective material-coordinate model assumes rho_d R^2 is constant.
"""
import time
import numpy as np
from scipy.integrate import solve_ivp

T_SCALE=20.0
C_SCALE=1.0
RHO_D0=350.0
LATENT=2.35e6
KAPPA=.60
C_REF=2.55
H_T=25.0
H_M=8e-7

def grid(n):
    s=np.linspace(0.,1.,n)
    x=1-(1-s)**2
    faces=np.r_[0.,(x[:-1]+x[1:])/2,1.]
    w=np.diff(faces**2) # sum=1: area-mean weights
    return x,faces,w

def properties(t,c,beta_d=0.):
    cc=np.maximum(c,.005)
    capacity=(760+90*cc)*(1850+2150*cc/(1+cc))
    k=.12+.20*cc/(1+cc)
    d=4.2e-4*np.exp(-.30/cc-3850/(t+273.15)+beta_d)
    return capacity,k,d

def radius(c,ctrl,w):
    return ctrl[5]*np.sqrt((1+KAPPA*np.dot(w,c))/(1+KAPPA*C_REF))

def environment(t,ctrl):
    # ctrl=[mean T, amplitude, period h, phase rad, C_eq, reference R0, start h]
    return ctrl[0]+ctrl[1]*np.sin(2*np.pi*(t+ctrl[6])/ctrl[2]+ctrl[3]),ctrl[4]

def rhs(t,y,beta,ctrl,n,return_checks=False):
    x,faces,w=grid(n);temp,c=y[:n],y[n:]
    a,k,d=properties(temp,c,beta[0]);r=radius(c,ctrl,w)
    ta,ceq=environment(t,ctrl)
    hm=H_M*np.exp(beta[1]);rho_d=RHO_D0*(ctrl[5]/r)**2
    jw=rho_d*hm*(c[-1]-ceq)
    heat_out=H_T*(temp[-1]-ta)+LATENT*jw
    kf=2*k[:-1]*k[1:]/(k[:-1]+k[1:])
    df=2*d[:-1]*d[1:]/(d[:-1]+d[1:])
    ft=np.r_[0.,kf*np.diff(temp)/np.diff(x),-r*heat_out]
    fc=np.r_[0.,df*np.diff(c)/np.diff(x),-r*hm*(c[-1]-ceq)]
    dt=7200*np.diff(faces*ft)/(w*a*r*r)
    dc=7200*np.diff(faces*fc)/(w*r*r)
    if return_checks:
        return dict(water_balance=float(np.dot(w,dc)+7200*hm/r*(c[-1]-ceq)),
                    heat_boundary_identity=float(np.dot(w*a,dt)+7200/r*heat_out),
                    radius=float(r),surface_water_flux_kg_m2_s=float(jw))
    return np.r_[dt,dc]

def solve(y0,beta,ctrl,times,n=None,rtol=2e-6,atol=2e-8):
    n=n or len(y0)//2
    times=np.asarray(times,dtype=float)
    if len(times)==1 and times[0]==0:return np.asarray(y0)[None,:]
    if not np.all(np.diff(times)>0) or times[0]<0:raise ValueError('ordered times required')
    # Radius/latent coupling is spatially dense through area-mean C. No falsely
    # banded Jacobian sparsity is supplied. Vectorized dense BDF is cheap here.
    sol=solve_ivp(lambda t,y:rhs(t,y,beta,ctrl,n),(0.,float(times[-1])),y0,
                  method='BDF',t_eval=times,rtol=rtol,atol=atol,max_step=.25)
    if not sol.success or not np.isfinite(sol.y).all():raise RuntimeError(sol.message)
    if np.min(sol.y[n:])<0:raise RuntimeError('negative C in reference integration')
    return sol.y.T

def interpolate_state(y,x_old,x_new):
    from scipy.interpolate import PchipInterpolator
    n=len(x_old)
    return np.r_[PchipInterpolator(x_old,y[:n])(x_new),PchipInterpolator(x_old,y[n:])(x_new)]

def observables(y,ctrl):
    n=y.shape[-1]//2;_,_,w=grid(n)
    c=y[...,n:];temp=y[...,:n]
    mean=c@w
    r=ctrl[5]*np.sqrt((1+KAPPA*mean)/(1+KAPPA*C_REF))
    return np.stack((mean,temp[...,-1],r/ctrl[5]),axis=-1)

def torch_properties(t,c,beta_d):
    import torch
    cc=c.clamp(min=.005)
    a=(760+90*cc)*(1850+2150*cc/(1+cc));k=.12+.20*cc/(1+cc)
    d=4.2e-4*torch.exp(-.30/cc-3850/(t+273.15)+beta_d)
    return a,k,d

def torch_radius(c,ctrl,w):
    import torch
    return ctrl[...,5]*torch.sqrt((1+KAPPA*(c*w).sum(-1))/(1+KAPPA*C_REF))

def torch_rhs(temp,c,beta,ctrl,times,x,faces,w):
    import torch
    a,k,d=torch_properties(temp,c,beta[:,None,None,0]);r=torch_radius(c,ctrl[:,None,:],w)
    ta=ctrl[:,None,0]+ctrl[:,None,1]*torch.sin(2*torch.pi*(times+ctrl[:,None,6])/ctrl[:,None,2]+ctrl[:,None,3])
    hm=H_M*torch.exp(beta[:,None,1]);rho_d=RHO_D0*(ctrl[:,None,5]/r)**2
    j=rho_d*hm*(c[...,-1]-ctrl[:,None,4]);heat=H_T*(temp[...,-1]-ta)+LATENT*j
    kf=2*k[...,:-1]*k[...,1:]/(k[...,:-1]+k[...,1:])
    df=2*d[...,:-1]*d[...,1:]/(d[...,:-1]+d[...,1:])
    z=torch.zeros_like(c[...,:1])
    ft=torch.cat((z,kf*torch.diff(temp)/torch.diff(x),(-r*heat)[...,None]),-1)
    fc=torch.cat((z,df*torch.diff(c)/torch.diff(x),(-r*hm*(c[...,-1]-ctrl[:,None,4]))[...,None]),-1)
    rt=7200*torch.diff(ft*faces)/(w*a*r[...,None]**2)
    rc=7200*torch.diff(fc*faces)/(w*r[...,None]**2)
    # Jacobi residual scaling handles stiffness without claiming an exact solve.
    coef_t=7200*k/(a*r[...,None]**2)
    coef_c=7200*d/r[...,None]**2
    dx=torch.cat((x[1:2]-x[:1],torch.minimum(torch.diff(x)[:-1],torch.diff(x)[1:]),x[-1:]-x[-2:-1]))
    pre_t=1+.02*coef_t/dx**2;pre_c=1+.02*coef_c/dx**2
    return rt,rc,pre_t,pre_c
