# Scrutiny checklist

Checks still to run before we trust that ODE3's log1p gas time (the default since 26 Nov 2026) scores well because the model is good, not because its convection parameters ($t_{g,0}$, $b$) were tuned to these trials. Background: `PARAMETER_STUDY.md`.

## What we know so far (26 Nov 2026)

**For the model:**
- It does not fit the training trials any better (log-likelihood −31.48, against −31.27 for the hypot form). The gain is only on held-out series.
- Every score is held out, and the folds start from values chosen without the data.
- JP-4's fitted $t_{g,0}$ and $b$ improve JP-8 a little when frozen (held-out Brier 0.214 → 0.209).

**Against it, or not yet settled:**
- 80% of the gain is one series, S138 (the only one at 3–3.4 m/s), and 40% is S118. The other four series get slightly worse or no better.
- Resampling the six series gives a 95% interval of −0.13 to +0.01 for the Brier improvement, so about a 9% chance it is not better at all.
- It was picked as the best of 10 models on the same held-out score, so 0.185 is optimistic.
- The log1p form came from Eloise's GAMM, fitted to these same trials, so the test is not independent of the choice of form.
- The fitted gas time barely changes with air speed (0.85 → 0.58 s from 0 to 3.35 m/s) and $k_s$ fell from 23 to 3.7 1/s to compensate. The parameters describe a gentler rise of MHSIT with air speed, not a measured convection time.
- Error against the report's Table 9 is worse: 17.8 °C, against 11.1 °C.

## Checks

| # | Check | What it would show | Cost | Status |
|---|---|---|---|---|
| S1 | **Equally flexible rivals:** the hypot form with $u_0$ uncapped, and a power law $t_g = t_{g,0}(1 + U/U_{\mathrm{ref}})^{-\beta}$ | If they also reach about 0.185, the gain comes from any gentler speed dependence, not the log1p form | ~10 min | To do |
| S2 | **Shuffled air speeds:** permute the velocities (within and across series), refit both forms, compare held-out | If log1p still wins, its edge is flexibility, not a real speed effect | ~10 min | To do |
| S3 | **Different rig:** fit the log1p form to Strasser's smooth cylinders and compare with the hypot form's held-out RMSE (27.8 K) | Whether the form helps on independent data | ~5 min | To do |
| S4 | **Hold out by speed band:** for example all trials above 2 m/s, then all below 0.5 m/s | A direct test of extrapolation in air speed | ~5 min | To do |
| S5 | **Nested cross-validation:** choose the model inside each training fold | Removes the bias from picking the best of 10 | ~30 min | To do |
| S6 | **New data:** other locations, JP-8 sprays, or new rig tests | The only definitive test | – | Needs data |
