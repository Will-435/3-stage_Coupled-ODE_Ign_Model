from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
fig=plt.figure(figsize=(12,13),facecolor='white')
fig.text(.05,.965,'Core equations and coefficient definitions',fontsize=19)
lines=[
 r'$\frac{dT}{dt}=k_1(T_s-T)+k_2(v)(T_a-T),\quad T(0)=T_0\ (=T_a\ \mathrm{by\ default})$',
 r'$\frac{dI}{dt}=\frac{1}{\tau_{\mathrm{chem}}(T(t),p)},\quad I(0)=0$',
 r'$k_1=\frac{h_s A_s}{m c_p},\quad k_2(v)=\frac{h_a(v)A_a}{m c_p},\quad h_a(v)=h_{a,\mathrm{ref}}(v/v_{\mathrm{ref}})^n$',
 r'$\tau_{\mathrm{chem}}(T,p)=\tau_0(p/p_0)^{-q}\exp[E_a/(RT)]$',
 r'$t_{\mathrm{res}}=\frac{L_{\mathrm{eff}}}{\sqrt{v^2+u_{\mathrm{loc}}^2}},\quad 0\leq t\leq\min(t_{\mathrm{ign}},t_{\mathrm{res}})$',
 r'$t_{\mathrm{ign}}=\inf\{t\geq0:I(t)\geq1\};\quad \mathrm{ignition\ if}\ t_{\mathrm{ign}}\leq t_{\mathrm{res}}$',
 r'$T_{s,\mathrm{crit}}=\inf\{T_s:\exists\,t\in[0,t_{\mathrm{res}}],\ I(t;T_s)\geq1\}$']
for i,line in enumerate(lines): fig.text(.06,.91-i*.053,line,fontsize=18)
fig.text(.05,.515,'Symbols',fontsize=19)
rows=[
('t','Elapsed time (s)'),('T(t)','Effective parcel temperature (K)'),('T_s','Hot-surface temperature (K)'),('T_a','Incoming air temperature (K)'),('T_0','Initial parcel temperature (K)'),('I','Dimensionless induction progress'),('k_1, k_2','Thermal rate coefficients (1/s)'),('h_s','Surface heat-transfer coefficient (W/m²/K)'),('h_a(v)','Air heat-transfer coefficient (W/m²/K)'),('h_(a,ref)','Reference air coefficient (W/m²/K)'),('A_s, A_a','Effective heat-transfer areas (m²)'),('m','Effective parcel mass (kg)'),('c_p','Parcel specific heat (J/kg/K)'),('v, v_ref','Air speed / reference speed (m/s)'),('n','Assumed velocity exponent'),('tau_chem','Chemical ignition-delay timescale (s)'),('tau_0','Delay prefactor (s)'),('p, p_0','Absolute / reference pressure (Pa)'),('q','Delay pressure exponent'),('E_a','Effective activation energy (J/mol)'),('R','Gas constant: 8.314462618 J/mol/K'),('L_eff','Effective heated path length (m)'),('u_loc','Positive residence speed floor (m/s)'),('t_res','Available heated-region residence time (s)'),('t_ign','First I=1 time; infinity if absent (s)'),('T_(s,crit)','Deterministic critical surface temperature (K)')]
for index,(symbol,meaning) in enumerate(rows):
    col=index//13;row=index%13
    fig.text(.05+.49*col,.475-.034*row,symbol,fontsize=11,weight='bold')
    fig.text(.16+.49*col,.475-.034*row,meaning,fontsize=10)
fig.savefig(root/'equations.png',dpi=180,bbox_inches='tight')
plt.close(fig)
