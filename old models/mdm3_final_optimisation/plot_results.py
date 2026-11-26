"""Generate the report comparison figure from the packaged models and results."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from engine import boundary_view, validate

ROOT = Path(__file__).resolve().parent
c = validate({})
b = boundary_view(c)
d = pd.read_csv(ROOT/'data/screening_metrics.csv')
d = d[d.date == 'All dates'].set_index('policy')
policies = ['fixed_200c', 'ode_50', 'logistic_50', 'ode_target95', 'logistic_target95']
labels = ['200°C screen', 'ODE · 50% cutoff', 'Logistic · 50% cutoff', 'ODE · 95% target', 'Logistic · 95% target']
ink = '#172e3b'
plt.rcParams.update({'font.size':10, 'axes.labelcolor':ink, 'text.color':ink,
                     'axes.spines.top':False, 'axes.spines.right':False})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6.1), gridspec_kw={'width_ratios':[1.24, 1]})
fig.subplots_adjust(left=.07,right=.96,bottom=.22,top=.70,wspace=.44)
fig.text(.07,.935,'Hot-surface ignition: boundary and screening comparison',fontsize=22,weight='bold')
fig.text(.07,.883,'JP-8 stream · Location 5 · Experimental reference and leave-one-date-out evaluation',fontsize=12,color='#476070')
ax.set_title('A  |  Where are the boundaries?',loc='left',weight='bold',pad=12)
ax.axvline(200,color='#606c75',ls=':',lw=2,label='Fixed 200°C screen')
ax.plot(b['ode_i1'],b['velocity_m_s'],color='#167b9e',lw=2,label='Coupled ODE: I = 1')
ax.plot(b['ode_p50'],b['velocity_m_s'],color='#167b9e',ls='--',label='Coupled ODE: P = 50%')
ax.plot(b['logistic_p50'],b['velocity_m_s'],color='#ad541f',ls='--',label='Logistic: P = 50%')
ax.plot(b['measured_mhsit_C'],b['measured_velocity_m_s'],'o-',color='#277657',lw=2,ms=5,label='Table 9 MHSIT (linear interpolation)')
ax.scatter(c['surface_C'],c['velocity_m_s'],marker='D',color='#302746',zorder=5,label='Example operating point')
ax.set(xlim=(170,830),ylim=(0,4.08),xlabel='Surface temperature (°C)',ylabel='Air velocity (m/s)')
ax.grid(alpha=.2)
ax.legend(loc='upper left',bbox_to_anchor=(-.02,1.0),fontsize=8.5,frameon=False)
ax.text(.02,.04,'Air: 48.9°C · 99.3 kPa abs.',transform=ax.transAxes,fontsize=9)
bx.set_title('B  |  What does screening miss or flag?',loc='left',weight='bold',pad=12)
y=np.arange(len(policies))
for off,key,label,color in [(-.17,'missed','Missed fires','#922b45'),(.17,'false_flags','False flags','#bd722c')]:
    n=d.loc[policies,key].to_numpy()
    bx.barh(y+off,n,height=.27,color=color,label=label)
    for yi,count in zip(y+off,n): bx.text(count+.8,yi,str(count),va='center',fontsize=9)
bx.set_yticks(y,labels)
bx.set(xlim=(0,63),xlabel='Number of trials')
bx.invert_yaxis();bx.set_axisbelow(True);bx.grid(axis='x',alpha=.24)
bx.legend(loc='upper left',bbox_to_anchor=(0,1.29),ncol=2,frameon=False,fontsize=9)
fig.text(.07,.12,'A: Table 9 is a descriptive reference at nominal conditions. Its source may overlap the model trials.',fontsize=10,color='#476070')
fig.text(.07,.08,'B: 89 trials (32 fires, 57 non-fires). The 95% target is used only to select cutoffs inside training dates.',fontsize=10,color='#476070')
fig.text(.07,.04,'On held-out dates: ODE 30/32 detected, logistic 29/32 detected at the 95% target. Neither matches the fixed screen’s 32/32.',fontsize=10,color='#476070')
fig.savefig(ROOT/'static/final_comparison.png',dpi=210)
