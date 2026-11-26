"""Research-informed structure; effective thermal parameters calibrated to trials."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import expit, logsumexp
from scipy.optimize import minimize, brentq
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import brier_score_loss,log_loss

ROOT=Path(__file__).resolve().parent/'data'
G,W=np.polynomial.legendre.leggauss(96)
L=.5715 # legacy scenario proxy, not measured stream heated-path length
E=158155.2;R=8.314462618;TAU=1.68e-11
# Effective rate bounds are numerical search constraints, NOT literature intervals.
BOUNDS=[(np.log(.03),np.log(100)),(np.log(.001),np.log(100)),(np.log(.02),np.log(5)),(-30,30),(np.log(.01),np.log(10))]
ANCHOR=np.log([3.,.5,.2])

def log_I(x,z,order=96):
    pressure,v,air,surface=np.asarray(x).T
    k1,kref,u=np.exp(z[:3]);k2=kref*np.sqrt(v/1.)
    residence=L/np.hypot(v,u)
    eq=(k1*surface+k2*air)/(k1+k2)
    g,w=(G,W) if order==96 else np.polynomial.legendre.leggauss(order)
    times=residence[:,None]*(g+1)/2
    T=eq[:,None]+(air-eq)[:,None]*np.exp(-(k1+k2)[:,None]*times)
    return np.log(residence/2)+logsumexp(np.log(w)-np.log(TAU)+2*np.log(pressure/101325)[:,None]-E/(R*T),axis=1)

def predict(x,z):return expit(z[3]+np.exp(z[4])*log_I(x,z))

def fit(x,y):
    def objective(z):
        eta=z[3]+np.exp(z[4])*log_I(x,z)
        return np.mean(np.logaddexp(0,eta)-y*eta)+.01*np.sum((z[:3]-ANCHOR)**2)+.005*z[4]**2
    starts=[np.r_[ANCHOR,0.,0.]]
    rng=np.random.default_rng(19)
    for _ in range(5):starts.append(np.r_[ANCHOR+rng.normal(0,1.2,3),rng.normal(),rng.normal(0,.5)])
    fits=[minimize(objective,z,method='L-BFGS-B',bounds=BOUNDS,options={'maxiter':700,'ftol':1e-10}) for z in starts]
    valid=[r for r in fits if r.success and np.isfinite(r.fun)]
    if not valid:raise RuntimeError('No converged optimization')
    best=min(valid,key=lambda r:r.fun)
    return best.x,{'converged_starts':len(valid),'starts':len(fits),'objective':float(best.fun)}

def main():
    df=pd.read_csv(ROOT/'trials.csv');y=df.fire.to_numpy()
    x=np.column_stack([df.air_pressure_psia*6894.757293,df.air_velocity_ft_s*.3048,(df.air_temp_F-32)*5/9+273.15,(df.duct_temp_F-32)*5/9+273.15])
    z,info=fit(x,y)
    lr=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=3000)).fit(x,y)
    pred=np.empty(len(y));base=np.empty(len(y));folds=[];constant=np.empty(len(y))
    for tr,te in LeaveOneGroupOut().split(x,y,df.test_date):
        a,details=fit(x[tr],y[tr]);pred[te]=predict(x[te],a)
        m=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=3000)).fit(x[tr],y[tr]);base[te]=m.predict_proba(x[te])[:,1]
        constant[te]=y[tr].mean()
        folds.append({'date':str(df.test_date.iloc[te[0]]),'n':len(te),'parameters':a.tolist(),**details})
    report={'n':len(y),'fires':int(y.sum()),'z':z.tolist(),'k1_s_inv':float(np.exp(z[0])),'k2_ref_s_inv':float(np.exp(z[1])),'local_speed_floor_m_s':float(np.exp(z[2])),
            'a':float(z[3]),'b':float(np.exp(z[4])),'full_fit':info,'folds':folds,
            'leave_date_out_brier':{'merged_calibrated':brier_score_loss(y,pred),'logistic':brier_score_loss(y,base),'training_fire_rate':brier_score_loss(y,constant)},
            'integration_logI_max_difference_96_vs_192':float(np.max(np.abs(log_I(x,z)-log_I(x,z,192))))}
    (ROOT/'calibration_results.json').write_text(json.dumps(report,indent=2))
    pd.DataFrame({'trial_id':df.trial_id,'date':df.test_date,'fire':y,'ode_heldout':pred,'logistic_heldout':base,'constant_heldout':constant}).to_csv(ROOT/'heldout.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,6),sharey=True)
    temps=np.linspace(550,800,251);rows=[]
    for ax,vft in zip(axes,[0,2,8]):
        grid=np.column_stack([np.full(len(temps),14.4*6894.757293),np.full(len(temps),vft*.3048),np.full(len(temps),(120-32)*5/9+273.15),temps+273.15])
        pp=predict(grid,z);ll=lr.predict_proba(grid)[:,1]
        ax.plot(temps,pp,label='Merged ODE + calibrated probability',lw=2.3)
        ax.plot(temps,ll,label='Logistic regression',lw=2.3,color='tab:orange')
        def f(t):
            query=grid[:1].copy();query[0,3]=t+273.15
            return log_I(query,z)[0]
        if f(300)*f(1500)<0:
            bc=brentq(f,300,1500)
            if 550<=bc<=800:ax.axvline(bc,color='.3',ls='--',label='I = 1 boundary')
        ax.set(title=f'Air velocity: {vft} ft/s',xlabel='Duct surface temperature (°C)',ylim=(0,1));ax.grid(alpha=.2)
        rows.extend(zip(np.full(len(temps),vft),temps,pp,ll))
    axes[0].set_ylabel('Predicted ignition probability')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.9),ncol=2,frameon=False,fontsize=10)
    fig.suptitle('JP-8 stream, location 5 | 14.4 psia, 120°F air',fontsize=14)
    fig.text(.5,.035,'Research-informed equation structure; effective coefficients fitted on 89 trials.\nFull-data fitted curves, not independent validation. Literature delay extrapolation remains provisional.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.12,1,.82));fig.savefig(ROOT/'comparison.png',dpi=180);plt.close(fig)
    pd.DataFrame(rows,columns=['v_ft_s','surface_C','ode_probability','logistic_probability']).to_csv(ROOT/'curves.csv',index=False)
    print(json.dumps({k:v for k,v in report.items() if k!='folds'},indent=2))

if __name__=='__main__':
    main()
    from export_model import main as export
    export()
