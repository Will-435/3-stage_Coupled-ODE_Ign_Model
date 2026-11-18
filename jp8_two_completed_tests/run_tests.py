"""Compare the measured Table 9 boundary and two JP-8 probability models."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import LeaveOneGroupOut

from jp8_hybrid import FIT_BOUNDS, HEATED_LENGTH_M, INITIAL, fit_hybrid, metrics, probability
from jp8_ode_v2 import Parameters, fit_summary, threshold_C
from train_pooled import fit_predict, load

ROOT = Path(__file__).resolve().parent


def thermal_logit(x, z):
    p, v, air, duct = x.T
    exposure = HEATED_LENGTH_M / np.hypot(v, np.exp(z[0]))
    heating = np.exp(z[1]) * np.sqrt(1 + v)
    exit_temp = duct + (air - duct) * np.exp(-heating * exposure)
    return z[2] + np.exp(z[3]) * (exit_temp - 450.) / 100. + z[4] * (p - 101.325) / 100.


def fit_thermal(x, y):
    def loss(z):
        logit = thermal_logit(x, z)
        return np.mean(np.logaddexp(0., logit) - y * logit) + .015 * np.sum((z[:2]-INITIAL[:2])**2)

    bounds = FIT_BOUNDS[:2] + [(-30., 30.), (-4.6, 4.6), (-100., 100.)]
    runs = [minimize(loss, guess, bounds=bounds, method='L-BFGS-B',
                     options={'maxiter':1000, 'ftol':1e-11}) for guess in
            ([0.,0.,0.,0.,0.],[0.,1.5,0.,.7,0.],[.7,.7,0.,1.,0.])]
    valid = [r for r in runs if r.success and np.isfinite(r.fun)]
    if not valid:
        raise RuntimeError('Heating-only fit failed')
    return min(valid,key=lambda r:r.fun).x


def boundary_test():
    table = pd.read_csv(ROOT/'jp8_table9_stream.csv')
    params = fit_summary(table, Parameters.length_m)
    pred = lambda v: np.array([threshold_C(i*.3048, (120.-32.)*5/9,
                                           14.4*6.894757293, params) for i in v])
    table['reported_mhsit_C'] = (table.mhsit_F - 32.)*5/9
    table['predicted_boundary_C'] = pred(table.velocity_ft_s)
    table['error_C'] = table.predicted_boundary_C - table.reported_mhsit_C
    table.to_csv(ROOT/'boundary_comparison.csv',index=False,float_format='%.6f')
    fig,ax = plt.subplots(figsize=(8,6),layout='constrained')
    for lo,hi,style,label in [(0,6,'-','ODE curve in fit range'),(6,11,'--','ODE extrapolation')]:
        v=np.linspace(lo,hi,120)
        ax.plot(v,pred(v),style,color='#087d76',lw=2,label=label)
    for split,sym,c,lab in [('fit','o','#38516d','Table 9 calibration'),
                             ('holdout','s','#b36319','Table 9 held out')]:
        d=table[table.split.eq(split)]
        # Original report gives asymmetric measurement uncertainty.
        ax.errorbar(d.velocity_ft_s,d.reported_mhsit_C,
                    yerr=[np.full(len(d),75*5/9),np.full(len(d),25*5/9)],
                    fmt=sym,ls='none',color=c,capsize=3,label=lab)
    ax.set(xlabel='Air velocity (ft/s)',ylabel='Duct temperature (°C)',
           title='JP-8 stream: ODE boundary vs reported MHSIT')
    ax.text(.015,.96,'Location 5 · no baffle · nominal 120 °F air / 14.4 psia',
            transform=ax.transAxes,va='top',fontsize=9)
    ax.legend(loc='lower right')
    ax.grid(alpha=.2)
    fig.savefig(ROOT/'boundary_vs_airflow.png',dpi=180)
    plt.close(fig)
    return {k:float(np.mean(np.abs(table.loc[table.split.eq(k),'error_C']))) for k in ('fit','holdout')}


def ablation_test():
    df,x=load(ROOT/'jp8_trials_clean.csv')
    y=df.fire.to_numpy()
    modes=df['mode'].to_numpy()
    dates=df.test_date
    names=('logistic','one_ode','two_ode')
    preds={n:np.full(len(df),np.nan) for n in names}
    for tr,te in LeaveOneGroupOut().split(x,y,dates):
        for mode in ('stream','spray'):
            fit,check=tr[modes[tr]==mode],te[modes[te]==mode]
            if not len(check):
                continue
            preds['logistic'][check],_=fit_predict('logistic','pooled',x[fit],y[fit],
                                                   np.zeros(len(fit)),x[check],np.zeros(len(check)))
            preds['one_ode'][check]=expit(thermal_logit(x[check],fit_thermal(x[fit],y[fit])))
            preds['two_ode'][check]=probability(x[check],fit_hybrid(x[fit],y[fit]))
    assert len(df)==167 and all(np.isfinite(p).all() for p in preds.values())
    prior=pd.read_csv(ROOT/'reference_holdout.csv')
    assert prior.trial_id.equals(df.trial_id)
    for name,prior_col in [('logistic','logistic_separate'),('two_ode','ode_separate')]:
        if name == 'logistic':
            np.testing.assert_allclose(preds[name],prior[prior_col],atol=1e-9)
        print(name, 'max difference from previous prediction file:', np.max(np.abs(preds[name]-prior[prior_col])))
    output=df[['trial_id','mode','test_date','fire']].assign(**preds)
    output.to_csv(ROOT/'ablation_heldout.csv',index=False)
    masks={'all':np.ones(len(df),bool),'stream':modes=='stream','spray':modes=='spray'}
    result={k:{n:metrics(y[m],p[m]) for n,p in preds.items()} for k,m in masks.items()}
    per_date=[]
    for (mode,date),group in output.groupby(['mode','test_date']):
        loss={name:float(((group[name]-group.fire)**2).mean()) for name in names}
        per_date.append(dict(mode=mode,test_date=date,n=len(group),**loss,
                             one_minus_two=loss['one_ode']-loss['two_ode']))
    pd.DataFrame(per_date).to_csv(ROOT/'ablation_by_date.csv',index=False)
    return result


if __name__=='__main__':
    result={'boundary_mae_C':boundary_test(),'heldout_metrics':ablation_test()}
    (ROOT/'test_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
