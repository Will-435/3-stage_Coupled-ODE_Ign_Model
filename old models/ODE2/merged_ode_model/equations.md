## Core equations and coefficient definitions

\[
\frac{dT}{dt}=k_1(T_s-T)+k_2(v)(T_a-T),\qquad T(0)=T_0\;(=T_a\text{ by default})
\]
\[
\frac{dI}{dt}=\frac{1}{\tau_{\mathrm{chem}}(T(t),p)},\qquad I(0)=0
\]
\[
k_1=\frac{h_s A_s}{m c_p},\qquad k_2(v)=\frac{h_a(v)A_a}{m c_p},\qquad
h_a(v)=h_{a,\mathrm{ref}}\left(\frac{v}{v_{\mathrm{ref}}}\right)^n
\]
\[
\tau_{\mathrm{chem}}(T,p)=\tau_0\left(\frac{p}{p_0}\right)^{-q}\exp\left(\frac{E_a}{RT}\right)
\]
\[
t_{\mathrm{res}}(v)=\frac{L_{\mathrm{eff}}}{\sqrt{v^2+u_{\mathrm{loc}}^2}},\qquad
0\leq t\leq\min(t_{\mathrm{ign}},t_{\mathrm{res}})
\]
\[
t_{\mathrm{ign}}=\inf\{t\geq0:I(t)\geq1\},\qquad
\text{ignition if }t_{\mathrm{ign}}\leq t_{\mathrm{res}}
\]
\[
T_{s,\mathrm{crit}}=\inf\{T_s:\exists\,t\in[0,t_{\mathrm{res}}],\ I(t;T_s)\geq1\}
\]

## Symbols

| Symbol | Meaning | SI unit |
|---|---|---|
| t | Elapsed time | s |
| T(t) | Effective fuel-vapour/air parcel temperature | K |
| T_s | Hot-surface temperature | K |
| T_a | Incoming air temperature | K |
| T_0 | Initial parcel temperature | K |
| I(t) | Accumulated induction progress | dimensionless |
| k_1 | Surface-to-parcel thermal rate coefficient | s⁻¹ |
| k_2(v) | Parcel-to-air thermal rate coefficient | s⁻¹ |
| h_s | Surface-to-parcel heat-transfer coefficient | W m⁻² K⁻¹ |
| h_a(v) | Velocity-dependent air heat-transfer coefficient | W m⁻² K⁻¹ |
| h_(a,ref) | Air heat-transfer coefficient at reference speed | W m⁻² K⁻¹ |
| A_s, A_a | Effective surface and air heat-transfer areas | m² |
| m | Effective parcel mass | kg |
| c_p | Parcel specific heat capacity | J kg⁻¹ K⁻¹ |
| v, v_ref | Imposed air speed and positive reference speed | m s⁻¹ |
| n | Assumed heat-transfer velocity exponent | dimensionless |
| tau_chem | Chemical ignition-delay timescale at fixed T and p | s |
| tau_0 | Ignition-delay prefactor | s |
| p, p_0 | Absolute pressure and reference pressure | Pa |
| q | Ignition-delay pressure exponent | dimensionless |
| E_a | Effective activation energy | J mol⁻¹ |
| R | Universal gas constant, 8.314462618 | J mol⁻¹ K⁻¹ |
| L_eff | Effective heated path length | m |
| u_loc | Positive effective residence-time speed floor | m s⁻¹ |
| t_res | Available residence time in the heated region | s |
| t_ign | First time at which I reaches 1; infinity if absent | s |
| T_(s,crit) | Deterministic critical surface temperature | K |
