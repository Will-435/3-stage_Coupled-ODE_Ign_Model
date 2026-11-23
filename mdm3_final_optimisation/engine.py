"""Dashboard model API. All numeric model calculations use SI units internally."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit, logsumexp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

ROOT=Path(__file__).resolve().parent
MODEL=json.loads((ROOT/'data/model.json').read_text())
NODES,WEIGHTS=np.polynomial.legendre.leggauss(96)


def log_progress(x, o=None):
    o=MODEL['ode'] if o is None else o
    pressure,v,air,surface=np.atleast_2d(x).T
    k1=o['k1_s_inv'];k2=o['k2_ref_s_inv']*(v/o['velocity_ref_m_s'])**o['velocity_exponent']
    residence=o['length_m']/np.hypot(v,o['local_speed_floor_m_s'])
    eq=(k1*surface+k2*air)/(k1+k2)
    times=residence[:,None]*(NODES+1)/2
    temp=eq[:,None]+(air-eq)[:,None]*np.exp(-(k1+k2)[:,None]*times)
    inverse_log=-np.log(o['tau_prefactor_s'])+o['pressure_exponent']*np.log(pressure/o['pressure_ref_Pa'])[:,None]-o['activation_energy_J_mol']/(o['R']*temp)
    return np.log(residence/2)+logsumexp(inverse_log+np.log(WEIGHTS),axis=1)


def probabilities(x):
    x=np.atleast_2d(x);o=MODEL['ode'];l=MODEL['logistic']
    score=log_progress(x)
    ode=expit(o['probability_intercept']+o['probability_slope']*score)
    logistic=expit(l['intercept']+((x-np.array(l['mean']))/l['scale'])@np.array(l['coefficients']))
    return ode,logistic,score


def validate(payload):
    if not isinstance(payload,dict):raise ValueError('Expected a JSON object')
    limits={'surface_C':(-50,1500),'air_C':(-50,700),'velocity_m_s':(0,30),'pressure_kPa_abs':(1,1000),'curve_min_C':(0,1500),'curve_max_C':(0,1500)}
    defaults={'surface_C':650.,'air_C':(120-32)*5/9,'velocity_m_s':.6096,'pressure_kPa_abs':14.4*6.894757293,'curve_min_C':550.,'curve_max_C':800.}
    c={}
    for key,(lo,hi) in limits.items():
        raw=payload.get(key,defaults[key])
        if isinstance(raw,bool):raise ValueError(f'{key} must be numeric')
        try:value=float(raw)
        except (ValueError,TypeError):raise ValueError(f'{key} must be numeric')
        if not np.isfinite(value) or not lo<=value<=hi:raise ValueError(f'{key} must be between {lo} and {hi}')
        c[key]=value
    if c['curve_max_C']-c['curve_min_C']<1:raise ValueError('Curve maximum must exceed minimum by at least 1°C')
    return c


def row(c, surface=None):
    return np.array([c['pressure_kPa_abs']*1000,c['velocity_m_s'],c['air_C']+273.15,(c['surface_C'] if surface is None else surface)+273.15])


def range_status(x):
    low=np.array(MODEL['training_ranges_si']['min']);high=np.array(MODEL['training_ranges_si']['max'])
    outside=(x<low)|(x>high)
    return {'within_individual_ranges':bool(not outside.any()),'outside_features':[MODEL['features_si'][i] for i in np.where(outside)[0]],
            'message':('Outside one or more observed input ranges; extrapolation.' if outside.any() else 'Within individual input ranges; the joint condition is not necessarily supported by observations.')}


def trajectory(x):
    pressure,v,air,surface=x;o=MODEL['ode'];k1=o['k1_s_inv'];k2=o['k2_ref_s_inv']*(v/o['velocity_ref_m_s'])**o['velocity_exponent']
    residence=o['length_m']/np.hypot(v,o['local_speed_floor_m_s'])
    def rhs(t,y):
        inv=np.exp(np.clip(-np.log(o['tau_prefactor_s'])+o['pressure_exponent']*np.log(pressure/o['pressure_ref_Pa'])-o['activation_energy_J_mol']/(o['R']*y[0]),-700,100))
        return [k1*(surface-y[0])+k2*(air-y[0]),inv]
    def ignition(t,y):return y[1]-1
    ignition.terminal=True;ignition.direction=1
    sol=solve_ivp(rhs,(0,residence),[air,0.],events=ignition,method='Radau',dense_output=True,rtol=1e-7,atol=[1e-6,1e-9],max_step=residence/50)
    if not sol.success:raise RuntimeError('Trajectory solver did not converge')
    t=np.linspace(0,sol.t[-1],181);T,I=sol.sol(t);hit=bool(len(sol.t_events[0]))
    return {'time_s':t.tolist(),'temperature_C':(T-273.15).tolist(),'induction':I.tolist(),'ignited':hit,
            'ignition_time_s':float(sol.t[-1]) if hit else None,'residence_time_s':float(residence),'progress_at_stop':float(I[-1]),'k1_s_inv':k1,'k2_s_inv':float(k2)}


def crossing(c,score,target=0):
    lo,hi=0.,1500.
    def f(t):return float(score(row(c,t))-target)
    a,b=f(lo),f(hi)
    if a>=0:return {'temperature_C':None,'status':'at_or_below_0_C'}
    if b<0:return {'temperature_C':None,'status':'not_found_below_1500_C'}
    return {'temperature_C':float(brentq(f,lo,hi,xtol=1e-5)),'status':'found'}


def predict(payload):
    c=validate(payload);x=row(c);pode,plr,score=probabilities(x)
    temps=np.linspace(c['curve_min_C'],c['curve_max_C'],251);grid=np.tile(x,(len(temps),1));grid[:,3]=temps+273.15
    a,b,_=probabilities(grid);o=MODEL['ode'];l=MODEL['logistic']
    boundary=crossing(c,lambda q:log_progress(q)[0])
    ode50=crossing(c,lambda q:o['probability_intercept']+o['probability_slope']*log_progress(q)[0])
    lr50=crossing(c,lambda q:l['intercept']+np.dot((q-np.array(l['mean']))/l['scale'],l['coefficients']))
    trials=np.array(MODEL['training_features_si']);labels=np.array([r['fire'] for r in TRIALS])
    marks=(trials[:,3]-273.15>=temps.min())&(trials[:,3]-273.15<=temps.max())
    return {'conditions':c,'ode_probability':float(pode[0]),'logistic_probability':float(plr[0]),'log_induction_at_exit':float(score[0]),
            'boundary':boundary,'ode_p50':ode50,'logistic_p50':lr50,'support':range_status(x),
            'boundary_view':boundary_view(c),'trajectory':trajectory(x),'curves':{'temperature_C':temps.tolist(),'ode':a.tolist(),'logistic':b.tolist(),
            'outside_individual_ranges':[not range_status(q)['within_individual_ranges'] for q in grid]},
            'observations':{'temperature_C':(trials[marks,3]-273.15).tolist(),'fire':labels[marks].tolist(),
                            'note':'All 89 training trials across different air conditions; not replicates of the selected operating point.'}}

import csv
with (ROOT/'data/trials.csv').open() as f:TRIALS=list(csv.DictReader(f))
for t in TRIALS:t['fire']=int(t['fire'])


def boundary_view(c):
    """Return model contours plus the nominal Table 9 reference if it applies."""
    reference = np.genfromtxt(ROOT/'data/jp8_table9_stream.csv', delimiter=',',
                              skip_header=1, usecols=(0, 1))
    measured_v, measured_t = reference[:, 0] * .3048, (reference[:, 1] - 32) * 5/9
    nominal = validate({})
    # These tolerances permit display rounding only, not transfer to other conditions.
    matching = (abs(c['air_C'] - nominal['air_C']) <= .06 and
                abs(c['pressure_kPa_abs'] - nominal['pressure_kPa_abs']) <= .06)
    o, l = MODEL['ode'], MODEL['logistic']
    speeds = np.linspace(0., MODEL['training_ranges_si']['max'][1], 81)
    funcs = {
        'ode_i1': lambda x: log_progress(x)[0],
        'ode_p50': lambda x: o['probability_intercept'] + o['probability_slope']*log_progress(x)[0],
        'logistic_p50': lambda x: l['intercept'] + np.dot((x-np.array(l['mean']))/l['scale'],l['coefficients']),
    }
    contours = {name: [crossing(dict(c, velocity_m_s=float(v)), f)['temperature_C'] for v in speeds]
                for name, f in funcs.items()}
    v = c['velocity_m_s']
    empirical = float(np.interp(v, measured_v, measured_t)) if matching and measured_v[0] <= v <= measured_v[-1] else None
    return {'velocity_m_s': speeds.tolist(), **contours, 'fixed_screen_C': 200.,
            'measured_velocity_m_s': measured_v.tolist() if matching else [],
            'measured_mhsit_C': measured_t.tolist() if matching else [],
            'interpolated_at_operating_point_C': empirical,
            'reference_conditions_match': matching}
