"""Evaluate stream-only, pooled and mode-aware JP-8 ignition models."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

from jp8_hybrid import FIT_BOUNDS, INITIAL, fit_hybrid, induction_progress, metrics, probability
from jp8_logistic import FEATURES

ROOT = Path(__file__).resolve().parent
METHODS = ('stream_only', 'pooled', 'mode_aware', 'separate')
FAMILIES = ('logistic', 'ode')


def load(path):
    df = pd.read_csv(path, parse_dates=['test_date'])
    if df.trial_id.isna().any() or not df.trial_id.is_unique:
        raise ValueError('Trial identifiers must be present and unique')
    if not df.fire.isin([0, 1]).all() or not df['mode'].isin(['stream', 'spray']).all():
        raise ValueError('Invalid binary outcome or mode')
    select = df.fuel.eq('JP-8') & df.article.eq('high_realism') & df.setup.eq('regular')
    df = df.loc[select].reset_index(drop=True)
    if df.empty or df.test_date.isna().any():
        raise ValueError('Missing eligible observations or dates')
    if not (df.configuration == df['mode'].map({'spray':'downstream','stream':'location_5'})).all():
        raise ValueError('Wrong injection configuration')
    df[FEATURES[0]] = df.air_pressure_psia * 6.894757293
    df[FEATURES[1]] = df.air_velocity_ft_s * .3048
    df[FEATURES[2]] = (df.air_temp_F - 32) * (5/9)
    df[FEATURES[3]] = (df.duct_temp_F - 32) * (5/9)
    x = df[FEATURES].to_numpy()
    if not np.isfinite(x).all() or (x[:,0]<=0).any() or (x[:,1]<0).any() or (x[:,2:]<=-273.15).any():
        raise ValueError('Invalid physical inputs')
    return df, x


def ode_logit(x, z):
    progress = induction_progress(x, z)
    return z[2] + np.exp(z[3]) * np.log(np.maximum(progress, 1e-300))


def fit_predict(family, method, x, y, mode, new, newmode):
    if method == 'separate':
        output, pars = np.empty(len(new)), {}
        for code, label in enumerate(('stream', 'spray')):
            tr, te = mode == code, newmode == code
            # Fit the same model family independently within this mode.
            # When absent from a test date, fit against a training row to
            # avoid passing an empty prediction array to scikit-learn.
            query = new[te] if te.any() else x[tr][:1]
            pred, pars[label] = fit_predict(family, 'pooled', x[tr], y[tr],
                                            mode[tr], query, np.full(len(query), code))
            if te.any():
                output[te] = pred
        return output, pars
    if method == 'stream_only':
        keep = mode == 0
        x, y, mode = x[keep], y[keep], mode[keep]
    if family == 'logistic':
        # Continuous inputs are standardised inside each fold; the binary
        # mode indicator stays 0/1 so it acts as an intercept shift.
        scaler = StandardScaler().fit(x)
        x, new = scaler.transform(x), scaler.transform(new)
        if method == 'mode_aware':
            x, new = np.c_[x, mode], np.c_[new, newmode]
        model = LogisticRegression(C=1, max_iter=2000).fit(x, y)
        pars = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                    intercept=float(model.intercept_[0]), coefficients=model.coef_[0].tolist())
        return model.predict_proba(new)[:,1], pars
    z = fit_hybrid(x, y)
    offset = 0.
    if method == 'mode_aware':
        # Keep the shared ODE structure. Only the observation model adds an
        # injection-configuration offset, regularised towards zero.
        def objective(w):
            logit = ode_logit(x, w[:4]) + w[4] * mode
            loss = (np.logaddexp(0., logit) - y * logit).mean()
            return loss + .015 * np.sum((w[:2]-INITIAL[:2])**2) + w[4]**2/(2*len(y))
        result = minimize(objective, np.r_[z,0.], method='L-BFGS-B',
                          bounds=FIT_BOUNDS+[(-12.,12.)],
                          options={'maxiter':500,'ftol':1e-10})
        if not result.success:
            raise RuntimeError(result.message)
        z, offset = result.x[:4], float(result.x[4])
    pars = dict(log_local_speed=float(z[0]),log_heating_rate=float(z[1]),
                intercept=float(z[2]),log_progress_slope=float(z[3]),
                spray_logit_shift=offset)
    return expit(ode_logit(new, z)+offset*newmode), pars


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'jp8_trials_clean.csv')
    parser.add_argument('--output-dir',type=Path,default=ROOT)
    args = parser.parse_args()
    df, x = load(args.data)
    y, m, dates = df.fire.to_numpy(), df['mode'].eq('spray').to_numpy(int), df.test_date
    names = [f'{f}_{s}' for f in FAMILIES for s in METHODS]
    oof = {name:np.full(len(df),np.nan) for name in names}
    folds = []
    for tr, te in LeaveOneGroupOut().split(x,y,dates):
        fold = {'date':str(dates.iloc[te[0]].date()), 'n':len(te), 'n_fire':int(y[te].sum())}
        for family in FAMILIES:
            for method in METHODS:
                name=f'{family}_{method}'
                pred, _ = fit_predict(family,method,x[tr],y[tr],m[tr],x[te],m[te])
                oof[name][te]=pred
                fold[name]=metrics(y[te],pred)
        folds.append(fold)
    summary, pars = {}, {}
    for family in FAMILIES:
        for method in METHODS:
            name=f'{family}_{method}'
            p=oof[name]
            if not np.isfinite(p).all():
                raise ValueError('Incomplete out-of-fold predictions')
            # Stream-only applied to spray is a transfer test, not a fit to spray.
            summary[name]={g:metrics(y[i],p[i]) for g,i in
                           [('all',np.ones(len(y),bool)),('stream',m==0),('spray',m==1)]}
            _,pars[name]=fit_predict(family,method,x,y,m,x,m)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    df.assign(**oof).to_csv(args.output_dir/'held_out_predictions.csv',index=False)
    out={'features':FEATURES,'test_method':'leave one test date out; mode shares the same fold',
         'metrics':summary,'folds':folds,'final_fits':pars}
    (args.output_dir/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    for name, counts in summary.items():
        print(name, {g:round(v['brier'],4) for g,v in counts.items()})


if __name__=='__main__':
    main()
