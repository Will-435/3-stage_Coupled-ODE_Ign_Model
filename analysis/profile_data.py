from pathlib import Path
import json,hashlib,re,io,zipfile
import numpy as np
import pandas as pd
import pdfplumber
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'analysis/data';OUT.mkdir(exist_ok=True)
curve_rows=[];stats=[]
metadata={
'AirPres_test1_100kPa.txt':('pressure',100,20,None),
'AirPres_test2_180kPa.txt':('pressure',180,20,None),
'AirPres_test3_250kPa.txt':('pressure',250,20,None),
'AirPres_test4_55kPa.txt':('pressure',55,20,None),
'AirTemp_test1_20C.txt':('air_temperature',100,20,25),
'AirTemp_test2_200C.txt':('air_temperature',100,200,25),
'FuelTemp_test1.txt':('fluid_temperature',100,20,25),
'FuelTemp_test2.txt':('fluid_temperature',100,20,100)}
for p in sorted((ROOT/'Input data/Data from RR Video Slides').glob('*.txt')):
 a=np.loadtxt(p);t=a[:,0];v=a[:,1]*.3048;family,pressure,air,fluid=metadata[p.name]
 for i,(ti,vi) in enumerate(zip(t,v)):
  curve_rows.append(dict(source=p.name,family=family,point_index=i+1,surface_temp_C=ti,air_velocity_ft_s=vi/.3048,air_velocity_m_s=vi,air_pressure_kPa_nominal=pressure,air_temp_C_nominal=air,fluid_temp_C_nominal=fluid,observation_type='digitised_boundary_not_trial'))
 s=dict(source=p.name,n=len(t),T_min_C=min(t),T_max_C=max(t),T_mean_C=t.mean(),T_sd_C=t.std(ddof=1),V_min_m_s=min(v),V_max_m_s=max(v),V_mean_m_s=v.mean(),V_sd_m_s=v.std(ddof=1),Pearson_T_V=np.corrcoef(t,v)[0,1],Spearman_T_V=np.corrcoef(pd.Series(t).rank(),pd.Series(v).rank())[0,1],row_lag1_T=np.corrcoef(t[:-1],t[1:])[0,1],row_lag1_V=np.corrcoef(v[:-1],v[1:])[0,1],delta_T_median_C=np.median(np.diff(t)),delta_T_min_C=min(np.diff(t)),delta_T_max_C=max(np.diff(t)),delta_V_median_m_s=np.median(np.diff(v)),reversed_T_steps=int(sum(np.diff(t)<0)),reversed_V_steps=int(sum(np.diff(v)<0)))
 stats.append(s)
pd.DataFrame(curve_rows).to_csv(OUT/'digitised_curves.csv',index=False)
pd.DataFrame(stats).to_csv(OUT/'digitised_curve_statistics.csv',index=False)
trials=[];pages=[];context=[];article=None
pattern=re.compile(r'^\s*(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+([FN])(?:\s+[\'\",]?(\d+(?:\.\d+)?))?\s*$')
with pdfplumber.open(ROOT/'INSANEDOC.pdf') as pdf:
 for n in range(143,196):
  txt=pdf.pages[n-1].extract_text(x_tolerance=3,y_tolerance=3) or '';count=0
  for line in txt.splitlines():
   if 'SIMPLE DUCT TEST' in line:article='simple_duct';context=[line]
   if 'HIGH REALISM TEST' in line:article='high_realism';context=[line]
   if re.search(r'JP-[48]|5606|83282|7808|LOCATION|location|ML/SEC|ml/sec|BAFFLE|baffle',line) and not pattern.match(line):context.append(line)
   m=pattern.match(line)
   if not m:continue
   v,air,pres,surf=map(float,m.group(1,2,3,4));fire=m.group(5);delay=float(m.group(6)) if m.group(6) else np.nan
   if not (0<=v<=40 and 0<=air<=900 and 0<pres<30 and 200<surf<1800):continue
   trials.append(dict(pdf_page=n,page_row=count+1,article=article,context=' | '.join(context[-4:]),air_velocity_ft_s=v,air_velocity_m_s=v*.3048,air_temp_F=air,air_temp_C=(air-32)*5/9,air_pressure_psia=pres,air_pressure_kPa=pres*6.894757293,initial_surface_temp_F=surf,initial_surface_temp_C=(surf-32)*5/9,ignition=int(fire=='F'),ignition_delay_s=delay,extraction_status='strict_text_parse_provisional_not_full_appendix'))
   count+=1
  pages.append(dict(pdf_page=n,strict_parsed_rows=count,text_characters=len(txt)))
trial_frame=pd.DataFrame(trials)
trial_frame['qa_flag']=''
trial_frame.loc[trial_frame.air_temp_F<60,'qa_flag']='air_temperature_below_60F_check_scan'
trial_frame.loc[(trial_frame.ignition==1)&trial_frame.ignition_delay_s.isna(),'qa_flag']=trial_frame.qa_flag+';missing_ignition_delay'
trial_frame.to_csv(OUT/'appendix_trials_text_parsed_provisional.csv',index=False)
screened=trial_frame[trial_frame.air_temp_F>=60]
screened[['air_velocity_m_s','air_temp_C','air_pressure_kPa','initial_surface_temp_C','ignition_delay_s']].describe().to_csv(OUT/'provisional_trial_feature_summary.csv')
screened[['air_velocity_m_s','air_temp_C','air_pressure_kPa','initial_surface_temp_C','ignition']].corr().to_csv(OUT/'provisional_trial_correlations.csv')
print('SCREENED descriptive subset',len(screened),'FIRES',int(screened.ignition.sum()),'NO FIRES',int((screened.ignition==0).sum()))
print(screened[['air_velocity_m_s','air_temp_C','air_pressure_kPa','initial_surface_temp_C','ignition_delay_s']].describe().round(3).to_string())
print(screened[['air_velocity_m_s','air_temp_C','air_pressure_kPa','initial_surface_temp_C','ignition']].corr().round(3).to_string())
pd.DataFrame(pages).to_csv(OUT/'appendix_extraction_coverage.csv',index=False)
print('CURVE POINTS',len(curve_rows),'CURVES',len(stats),'STRICT TRIALS',len(trials))
d=pd.DataFrame(trials);print('Strict subset articles',d.article.value_counts().to_dict());print(d[['air_velocity_m_s','air_temp_C','air_pressure_kPa','initial_surface_temp_C','ignition','ignition_delay_s']].describe().round(3).to_string())
print('Strict subset Pearson:');print(d[['air_velocity_m_s','air_temp_C','air_pressure_kPa','initial_surface_temp_C','ignition']].corr().round(3).to_string())
print('strict subset missing ignition delay among fires',int(d[d.ignition==1].ignition_delay_s.isna().sum()))
# Inventory original sources only. Preserve originals in place.
files=[]
for p in sorted(ROOT.rglob('*')):
 if not p.is_file() or ('analysis' in p.relative_to(ROOT).parts or 'models' in p.relative_to(ROOT).parts) or p.name in {'.DS_Store','PROJECT_CONTEXT.md'} or '.git' in p.parts:continue
 files.append(dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),extension=p.suffix.lower()))
pd.DataFrame(files).to_csv(OUT/'source_inventory.csv',index=False)
print('original files',len(files))
