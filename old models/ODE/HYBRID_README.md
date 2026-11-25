# JP-8 ODE-to-probability prototype

This is one connected mathematical model: four measured inputs (air pressure,
ventilation velocity, air temperature, duct temperature) enter a simplified
physical ODE system. The output induction progress `I` enters a fitted
observation equation to produce a predicted probability of Fire. It is
restricted to JP-8 stream injection at high-realism location 5. It is not
an engineering-validated probability or a recommendation for a safe duct
temperature.

## Model

    dT/dt = kh(v)*(Ts - T),                  T(0)=Ta
    dI/dt = 1/tauchem(T,p),                 I(0)=0
    tauchem = f*exp(E/(R*T_K))/(p/101.325 kPa)^2
    exposure = L_eff/sqrt(v^2 + u_local^2)
    kh(v) = kh0*sqrt(1+v/(1 m/s))
    P(Fire|x) = sigmoid(a + b*log(I_at_exposure)),  b>0

The JP-8 effective chemistry constants `f=1.68e-8 ms/atm^2` and
`E=37.8 kcal/mol` come from the supplied INSANEDOC report (Appendix C/D).
Thermal trajectory is solved analytically; progress is integrated using
32-point Gauss-Legendre quadrature. `L_eff=0.5715 m` is a *scenario* length
borrowed from the source report's projected hot path in its spray analysis,
not a measured stream/location-5 path. The heating law, local speed floor,
initial reactive-mixture temperature `T(0)=Ta` and monotone sigmoid link
are explicit assumptions. Boiling, vaporization, local velocity and
composition are not resolved.

`u_local`, `kh0`, `a` and `b` are fitted together by penalized binary
likelihood. The small fixed 0.015 penalty stabilizes the first two
log-parameters toward generic 1 m/s and 1/s scales; those scales do not
come from Table 9. This means physical parameters are *effective* and not
independently identified. The fitted observation intercept is free:
`I=1` in yesterday's deterministic ODE does **not** generally map to
`P=50%` in this hybrid model. Its P=50% progress is stored as `I_at_p50`.

## Source, validation and results

Training data: 66 report Appendix A JP-8 stream/location-5 injections
from five experiment series (26 Fire, 40 No Fire). Some OCR-derived entries
need visual verification against original pages. Table 9 MHSIT values
are not used for fitting this hybrid model or for the series-wise check.
They may summarize some of the same injections and cannot be presented
as independent validation.

For comparison, the baseline is the existing four-input standardized
scikit-learn logistic regression, C=1. Both models use the same series
holdout splits and are refitted on training series only. Aggregated
out-of-series results:

                           ODE + link    Direct logistic
    Brier (lower better)       0.253          0.250
    log loss (lower better)    1.121          2.364
    ROC AUC (higher better)    0.698          0.714

The large logistic log-loss is driven substantially by the lone
high-pressure series A45: omitting it from training makes pressure
extrapolation poor. This is a five-series diagnostic, not stable evidence
that one model wins. On Brier and AUC the hybrid does not improve on
direct logistic regression. Figure `jp8_hybrid_vs_logistic.png` shows
full-data refits for visual comparison at fixed pressure/air temperature;
it is not an out-of-sample performance figure.

The dashed vertical line in each panel is the *earlier deterministic ODE v2*
`I=1` boundary, fitted separately to Table 9 summary threshold temperatures
at 0, 1, 2, 4 and 6 ft/s. At 0, 2 and 8 ft/s its predicted duct temperatures
are approximately 633, 618 and 721 °C, respectively; the last is outside
that fit range. In the original boundary plot, velocity is the horizontal
axis and threshold duct temperature is the vertical axis. Here velocity is
fixed within each panel, so the same boundary temperature appears as a
vertical marker on the duct-temperature axis. It is neither the hybrid
`P=50%` threshold nor an independently validated reference: Table 9 may
summarize some of the same injection trials.

## Reproduce

Install `numpy pandas scipy matplotlib scikit-learn joblib`, then in this
folder run:

    python jp8_hybrid.py
    python jp8_hybrid.py --velocity-ft-s 4 --duct-temp-F 1250 --air-temp-F 120 --pressure-psia 14.4

Each run refits both models, performs leave-one-series-out diagnostics,
prints an example prediction and writes:

    jp8_hybrid_vs_logistic.png
    jp8_hybrid_results.json
    jp8_hybrid_held_out.csv
    jp8_hybrid_parameters.json
    jp8_hybrid_logistic_baseline.joblib

For the requested operating point, `hybrid_progress_I` is the physical
score, `hybrid_probability` is the converted probability, and
`logistic_probability` is the separate data-model benchmark. The
`hybrid_p50_duct_C` field solves P=50% for duct temperature.

The probability curves are fitted using individual trials from Appendix A, while the dashed \(I=1\) boundary is fitted separately using the summary data in Table 9. These should not be treated as independent validation, since Table 9 may summarise some of the same trials.

Next: verify the transcribed trials, obtain independent local-flow and
heated-path estimates for JP-8 stream, and evaluate on new experimental
series. Until then, keep both models labelled as prototypes and display
their support limits in the engineering interface.
