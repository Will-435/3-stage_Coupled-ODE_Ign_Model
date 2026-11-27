"""
bayes_uncertainty_ode3.py  --  Bayesian parameter uncertainty for the ODE3 (probit, stream) model.
Self-contained: ODE3 model port + adaptive random-walk Metropolis with the RECOMMENDED priors.

Parameters theta = [log k_s, log k_g, log t_g0, log sigma, b_g]
Priors (recommended set):
  log k_s   ~ N(0, 2^2)            log k_g ~ N(0, 2^2)
  log t_g0  ~ N(0, 1.5^2)          log sigma ~ N(ln 30, 1^2)
  b_g       ~ half-normal(scale 2)
Hard bounds: k_s in [1e-3,1e3], k_g in [1e-4,1e3], t_g0 in [0.01,30] s, sigma in [2,400] K, b_g in [0,50].
Usage:  python bayes_uncertainty_ode3.py [n_iter] [burn] [chains]
Writes posterior_draws.npy, posterior_summary.json
"""
import sys, json, time
import numpy as np
from scipy.special import log_ndtr, logsumexp

ZC=273.15; R_KCAL=0.0019872; P0=101.325; UREF=0.3048
LOGF=np.log(1.68e-8*1e-3); EOR=37.8/R_KCAL; NP=2.0
TB=192+ZC; RHO=810.; CL=1950.; DD=3e-3; HK=440.; PR=0.7; TRES=10.0
NODES,W=np.polynomial.legendre.leggauss(96); X=(NODES+1)/2; LW=np.log(W)

TS=np.array([645,613.89,588.89,560.56,560.56,562.22,645.56,618.33,591.67,561.67,536.11,531.11,507.78,508.33,506.67,481.67,476.67,476.67,477.78,479.44,477.78,532.78,587.78,561.67,535,531.67,536.67,536.11,642.22,614.44,610,610.56,587.22,583.33,583.89,588.89,560.56,559.44,561.67,730,726.67,723.33,726.67,728.33,713.89,713.89,698.89,670.56,644.44,631.67,626.67,696.11,662.22,646.11,636.67,637.78,650,621.67,615.56,625,596.11,593.89,592.22,650,621.67,596.11,595,593.89,653.33,623.33,596.67,592.78,591.67,705.56,681.11,650.56,622.22,620.56,620,677.78,655.56,648.33,648.89,708.33,682.78,682.78,655,650.56,648.33])
U=np.array([0.3018,0.3018,0.317,0.317,0.3048,0.3018,0.6187,0.6218,0.6157,0.6187,0.6096,0.6126,0.6187,0.6096,0.6218,0.6157,0.6005,0.6066,0.6066,0.6066,0.6005,0.6279,0.6248,0.6218,0.6157,0.6157,0.6096,0.6218,0.5883,0.6005,0.6248,0.6218,0.6096,0.6157,0.6096,0.5944,0.6279,0.6035,0.6096,0.573,0.6218,0.6218,0.6309,0.6645,0.6096,0.6187,3.557,3.5143,3.3437,3.2979,3.2736,3.4869,3.4534,3.7704,3.4717,3.2614,0,0,0,0,0,0,0,0.3292,0.3292,0.3261,0.3475,0.3597,0.637,0.6309,0.634,0.6767,0.6675,1.2314,1.2497,1.2405,1.2405,1.2649,1.2893,1.8532,1.8562,1.9233,1.8715,2.478,2.4628,2.4354,2.4049,2.4506,2.4628])
TA=np.array([68.33,69.44,67.78,64.44,80.56,87.78,141.11,145.56,147.22,148.33,147.78,149.44,146.11,146.67,148.33,150,148.33,150.56,151.11,153.33,155.56,299.44,297.78,301.11,300,296.11,294.44,301.67,38.33,38.33,42.78,45,39.44,42.78,42.78,300.56,298.33,290,300,28.33,45,56.11,71.67,50.56,60.56,70.56,25,26.11,23.89,23.33,22.22,26.11,23.33,23.33,22.78,22.78,55,53.33,64.44,77.78,56.11,72.78,83.89,62.22,60,56.11,75.56,88.33,55.56,51.67,55,74.44,85,52.78,56.67,51.67,52.78,67.78,73.89,47.78,52.22,64.44,69.44,48.33,48.33,46.67,45.56,52.78,56.11])
PK=np.array([99.56,99.56,99.63,99.56,99.56,99.56,99.91,99.91,99.97,99.97,99.97,99.91,99.91,99.84,99.91,99.91,99.91,99.91,99.91,99.91,99.91,98.6,98.6,98.6,98.53,98.53,98.53,98.53,98.11,98.11,98.11,98.11,98.18,98.11,98.18,99.01,99.01,99.01,99.01,69.5,69.02,70.33,99.08,34.54,35.23,34.75,139.14,139,140.1,139,138.86,98.87,98.87,98.94,98.87,98.8,99.01,99.01,99.08,99.08,99.08,99.08,99.15,99.08,99.08,99.08,99.08,99.08,99.01,99.08,99.01,99.08,99.08,99.08,99.01,99.01,99.01,99.08,99.08,99.08,99.01,99.08,99.01,99.15,99.08,99.08,99.08,99.15,99.08])
FIRE=np.array([int(c) for c in "11100011110100100000001100001001000100000010001100011000100100011000110001110001000111000"],float)
TS_K=TS+ZC; TA_K=TA+ZC
assert len(TS)==len(U)==len(TA)==len(PK)==len(FIRE)==89 and FIRE.sum()==32

def air_k(T): return 2.414e-2*(T/ZC)**0.82
def air_nu(T,p): return 1.33e-5*(T/ZC)**1.76*(P0/p)

def film_threshold(Ta,Uv,p,Tc=20+ZC):
    Tc=min(Tc,TB); heat=RHO*CL*DD
    Tfilm=0.5*(Ta+TB); re=Uv*DD/air_nu(Tfilm,p)
    had=air_k(Tfilm)/DD*(2+0.6*np.sqrt(re)*PR**(1/3))
    kd=1.5*HK/heat; kad=3*had/heat; rate=kd+kad
    Tinf=TB+(TB-Tc)/np.expm1(rate*TRES)
    return (rate*Tinf-kad*Ta)/kd

def logI_and_slope(Ts,Ta,Uv,p,theta):
    ks,kg=np.exp(theta[0]),np.exp(theta[1]); t0=np.exp(theta[2]); b=theta[4]
    tG=t0/(1+b*np.log1p(Uv/UREF)); rate=ks+kg
    Teq=(ks*Ts+kg*Ta)/rate
    t=tG[:,None]*X
    ex=np.exp(-rate*t)
    T=Teq[:,None]+(TB-Teq[:,None])*ex
    terms=(NP*np.log(p/P0)-LOGF)[:,None]-EOR/T+LW
    m=terms.max(axis=1); e=np.exp(terms-m[:,None]); s=e.sum(axis=1)
    f=np.log(tG/2)+m+np.log(s)
    dT=(ks/rate)*(1-ex)
    d=(e*(EOR/T**2)*dT).sum(axis=1)/s
    return f,d

def chem_threshold(Ta,Uv,p,theta,guess=None,iters=8):
    n=len(Ta); T=np.full(n,700.0) if guess is None else guess.copy()
    for _ in range(iters):
        f,d=logI_and_slope(T,Ta,Uv,p,theta)
        step=np.where(d>1e-12,f/np.maximum(d,1e-12),0.0)
        T=np.clip(T-step,Ta,2500.0)
    f,_=logI_and_slope(T,Ta,Uv,p,theta)
    out=T.copy()
    bad=np.abs(f)>1e-6
    out[bad&(f<0)]=np.inf   # never reaches I=1 below 2500 K (or not converged from the left)
    # at Ta already above I=1
    f0,_=logI_and_slope(Ta,Ta,Uv,p,theta)
    out[f0>=0]=Ta[f0>=0]
    # points flagged bad with f>0: fall back to bisection
    idx=np.where(bad&(f>=0)&(f0<0))[0]
    if len(idx):
        lo=Ta[idx].copy(); hi=np.full(len(idx),2500.)
        for _ in range(50):
            mid=0.5*(lo+hi); fm,_=logI_and_slope_sub(mid,idx,Ta,Uv,p,theta)
            lo=np.where(fm<0,mid,lo); hi=np.where(fm<0,hi,mid)
        out[idx]=0.5*(lo+hi)
    return out

def logI_and_slope_sub(T,idx,Ta,Uv,p,theta):
    return logI_and_slope(T,Ta[idx],Uv[idx],p[idx],theta)

FILM=film_threshold(TA_K,U,PK)

def mhsit(theta,Ta=TA_K,Uv=U,p=PK,film=None,guess=None):
    c=chem_threshold(Ta,Uv,p,theta,guess)
    f=FILM if film is None else film
    return np.maximum(c,f),c

def loglik(theta,guess=None):
    m,c=mhsit(theta,guess=guess)
    sig=np.exp(theta[3])
    z=(TS_K-m)/sig
    z=np.where(np.isfinite(z),z,-np.inf)
    ll=np.where(FIRE==1,log_ndtr(z),log_ndtr(-z))
    return float(ll.sum()), c

# ----------------------------- priors and bounds -----------------------------
LN = np.log
BOUNDS = [(LN(1e-3), LN(1e3)), (LN(1e-4), LN(1e3)), (LN(.01), LN(30)), (LN(2), LN(400)), (0., 50.)]
PRIORS = [('n', 0., 2.), ('n', 0., 2.), ('n', 0., 1.5), ('n', LN(30.), 1.), ('hn', 2.)]
NAMES = ['log_ks', 'log_kg', 'log_tg0', 'log_sigma', 'b_g']

def log_post(theta):
    lo = np.array([b[0] for b in BOUNDS]); hi = np.array([b[1] for b in BOUNDS])
    if np.any(theta < lo) or np.any(theta > hi): return -np.inf
    pr = 0.
    for x, p in zip(theta, PRIORS):
        if p[0] == 'n': pr += -0.5 * ((x - p[1]) / p[2]) ** 2
        elif p[0] == 'hn': pr += -0.5 * (x / p[1]) ** 2
    ll, _ = loglik(theta)
    return ll + pr if np.isfinite(ll) else -np.inf

def _hessian(f, x, h=2e-3):
    n = len(x); H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            ei = np.eye(n)[i]*h; ej = np.eye(n)[j]*h
            H[i, j] = H[j, i] = (f(x+ei+ej) - f(x+ei-ej) - f(x-ei+ej) + f(x-ei-ej)) / (4*h*h)
    return H

def _ess(c):
    c = c - c.mean(); n = len(c); f = np.fft.rfft(c, 2*n); a = np.fft.irfft(f*np.conj(f))[:n]; a /= a[0]; t = 0.
    for k in range(1, n-1, 2):
        s = a[k] + a[k+1]
        if s < 0: break
        t += s
    return n / (1 + 2*t)

def _rhat(chs):
    parts = [p for c in chs for p in np.array_split(c, 2)]; m = min(len(p) for p in parts)
    parts = np.array([p[:m] for p in parts]); W = parts.var(axis=1, ddof=1).mean(); B = m*parts.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((m-1)/m*W + B/m) / W))

def sample(n_iter=15000, burn=5000, chains=4, seed=7):
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed); lo = np.array([b[0] for b in BOUNDS]); hi = np.array([b[1] for b in BOUNDS])
    nl = lambda x: -log_post(x) if np.isfinite(log_post(x)) else 1e10
    best = None
    for s in [np.array([0.3, -0.8, 1.07, 4.13, 0.24]), np.array([1.5, 0., 0., 3.5, 1.]), np.array([-1., -1., 1.5, 4.5, .1])]:
        r = minimize(nl, np.clip(s, lo+1e-6, hi-1e-6), method='Nelder-Mead', options={'xatol': 1e-5, 'fatol': 1e-8, 'maxiter': 4000, 'maxfev': 4000})
        if best is None or r.fun < best.fun: best = r
    mapx = best.x
    H = _hessian(lambda x: nl(x) if np.isfinite(log_post(x)) else 1e6, mapx)
    w, V = np.linalg.eigh((H+H.T)/2); w = np.maximum(w, 1e-3*np.abs(w).max()); cov0 = V @ np.diag(1/w) @ V.T; cov0 = (cov0+cov0.T)/2
    out, accs = [], []
    for c in range(chains):
        L = np.linalg.cholesky(cov0 + 1e-9*np.eye(5)); x = mapx + 0.5*L @ rng.standard_normal(5)
        while not np.isfinite(log_post(x)): x = mapx + 0.2*L @ rng.standard_normal(5)
        cur = log_post(x); cov = cov0.copy(); scale = 2.38**2/5; hist = np.empty((n_iter, 5)); blk = 0; tot = 0
        chol = np.linalg.cholesky(cov*scale + 1e-12*np.eye(5))
        for i in range(n_iter):
            prop = x + chol @ rng.standard_normal(5); lp = log_post(prop)
            if np.log(rng.random()) < lp - cur:
                x, cur = prop, lp; blk += 1; tot += 1 if i >= burn else 0
            hist[i] = x
            if i < burn and (i+1) % 500 == 0:          # adapt proposal covariance and scale during burn-in only
                if i >= 1000:
                    cv = np.cov(hist[i//2:i+1].T)
                    if np.all(np.linalg.eigvalsh(cv) > 0): cov = 0.5*cov + 0.5*cv
                scale *= np.exp(0.7*(blk/500 - 0.23)); blk = 0
                chol = np.linalg.cholesky(cov*scale + 1e-10*np.eye(5))
        accs.append(tot/(n_iter-burn)); out.append(hist[burn:])
    pool = np.vstack(out); draws = pool[np.linspace(0, len(pool)-1, 1000).astype(int)]
    summ = {n: [float(np.percentile(pool[:, i], q)) for q in (2.5, 50, 97.5)] for i, n in enumerate(NAMES)}
    diag = {'acceptance': accs, 'rhat': {n: _rhat([c[:, i] for c in out]) for i, n in enumerate(NAMES)},
            'ess': {n: float(sum(_ess(c[:, i]) for c in out)) for i, n in enumerate(NAMES)}, 'map': mapx.tolist()}
    return draws, summ, diag

def threshold_band(draws, P, Ta_C, U_ms, p_kPa):
    """Surface temperature (C) for ignition probability P: T_P = MHSIT + sigma * Phi^-1(P); returns (2.5, 50, 97.5)% over draws."""
    from scipy.stats import norm
    Ta = np.atleast_1d(np.full_like(np.atleast_1d(U_ms), Ta_C, dtype=float)) + ZC
    Uv = np.atleast_1d(np.asarray(U_ms, float)); p = np.full_like(Uv, p_kPa); film = film_threshold(Ta, Uv, p)
    T = np.array([mhsit(t, Ta, Uv, p, film)[0] - ZC + norm.ppf(P)*np.exp(t[3]) for t in draws])
    return np.percentile(T, [2.5, 50, 97.5], axis=0)

if __name__ == '__main__':
    a = [int(x) for x in sys.argv[1:4]]; n_iter, burn, chains = (a + [15000, 5000, 4][len(a):])
    t0 = time.time(); draws, summ, diag = sample(n_iter, burn, chains)
    np.save('posterior_draws.npy', draws); json.dump({'summary': summ, 'diagnostics': diag}, open('posterior_summary.json', 'w'), indent=1)
    for n, v in summ.items(): print(f'{n:10s} median {v[1]:7.3f}  95% [{v[0]:.3f}, {v[2]:.3f}]')
    print('R-hat', {k: round(v, 3) for k, v in diag['rhat'].items()}, ' min ESS', round(min(diag['ess'].values())), ' acc', [round(x, 2) for x in diag['acceptance']], f'{time.time()-t0:.0f}s')
