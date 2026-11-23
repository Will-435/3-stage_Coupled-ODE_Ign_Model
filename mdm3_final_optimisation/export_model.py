"""Export the existing calibrated ODE and a matched logistic baseline as JSON."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
ROOT=Path(__file__).resolve().parent

def main():
    df=pd.read_csv(ROOT/'data/trials.csv')
    x=np.column_stack([df.air_pressure_psia*6894.757293,df.air_velocity_ft_s*.3048,(df.air_temp_F-32)*5/9+273.15,(df.duct_temp_F-32)*5/9+273.15])
    y=df.fire.to_numpy()
    fit=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=3000)).fit(x,y)
    scale=fit.named_steps['standardscaler'];lr=fit.named_steps['logisticregression']
    calibrated=json.loads((ROOT/'data/calibration_results.json').read_text())
    artifact={
      'schema_version':1,'fuel':'JP-8','configuration':'Stream · location 5 · high-realism rig',
      'status':'Exploratory data-calibrated model; not engineering validated.',
      'n_trials':len(df),'n_fires':int(y.sum()),'n_dates':int(df.test_date.nunique()),
      'features_si':['pressure_Pa_abs','air_velocity_m_s','air_temperature_K','surface_temperature_K'],
      'ode':{'k1_s_inv':calibrated['k1_s_inv'],'k2_ref_s_inv':calibrated['k2_ref_s_inv'],
             'local_speed_floor_m_s':calibrated['local_speed_floor_m_s'],'length_m':.5715,
             'velocity_ref_m_s':1.,'velocity_exponent':.5,'tau_prefactor_s':1.68e-11,
             'activation_energy_J_mol':158155.2,'pressure_ref_Pa':101325.,'pressure_exponent':2.,
             'R':8.314462618,'probability_intercept':calibrated['a'],'probability_slope':calibrated['b']},
      'logistic':{'mean':scale.mean_.tolist(),'scale':scale.scale_.tolist(),'intercept':float(lr.intercept_[0]),'coefficients':lr.coef_[0].tolist()},
      'training_ranges_si':{'min':x.min(axis=0).tolist(),'max':x.max(axis=0).tolist()},
      'training_features_si':x.tolist(),
      'leave_date_out_brier':calibrated['leave_date_out_brier'],
      'provenance':{'trials':'Existing Appendix A extraction: 89 regular JP-8 stream/location-5 trials; baffles and spray excluded.',
                    'calibration':'Imported from merged_calibrated/refit.py, six starts, regularized joint fitting, 8-date holdout.',
                    'length':'0.5715 m legacy scenario proxy, not measured stream heated path.',
                    'delay':'Legacy Arrhenius correlation; near-atmospheric applicability remains provisional.'}}
    (ROOT/'data/model.json').write_text(json.dumps(artifact,indent=2))
    print('Exported model.json; no training is required when starting the dashboard.')
if __name__=='__main__':main()
