# MHSIT semi-linear GAMM

Python modelling stage of the Hot Surface Ignition Temperature tool (Bristol MDM3 with Rolls-Royce).
It fits a binomial GAMM with run and day random effects to go/no-go injection data and returns, for any
fluid and set of ventilation conditions, the minimum hot surface ignition temperature at a stated
ignition probability, T_q, with a one-sided 95% lower bound, a data-support label and a refusal status.

Everything here runs on synthetic data with the same schema as `appendixA_clean.csv`
(Johnson, Roth and Moussa, AFWAL-TR-88-2101, Appendix A).

## Running it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m mhsit.synth --config config.yaml
.venv/bin/python -m mhsit.run_all --config config.yaml
.venv/bin/python -m pytest -q tests
```

Run every command from this folder. `mhsit.synth` writes `../data/input/numerical/synthetic/injections_synthetic.csv`
and `synthetic_truth.json` next to it and prints a comparison against the real data. `mhsit.run_all` does
everything else. A full run is four Bayesian fits of about 30 s each, then 10 cross-validation folds
in 5 parallel processes. Expect about 15 minutes on an idle 14-core laptop. It took 46 minutes in testing
on a busy machine.

Useful flags for `run_all`:

- `--reuse-cache` reuses fits and cross-validation from `../data/output/numerical/mhsit_gamm/model/cache` when the data and config are unchanged. Redrawing tables and figures then takes about 2 minutes.
- `--quick` is a smoke test with a tiny sampler, 3 folds and no R-hat stop. Its numbers mean nothing.
- `--skip-cv` and `--skip-figures` skip those stages.

Tested on Python 3.13.5. The code avoids 3.12-only syntax so it should run on 3.11, which the brief targets.
PyMC is required. There is no fallback. nutpie is used when installed.

## Switching to the real data

Change one line in `config.yaml`:

```yaml
input_csv: ../data/input/numerical/appendixA_clean.csv
```

Nothing else changes. The loader keeps the 17 required columns and ignores the rest, re-derives the
nominal levels and SI columns, and drops flagged rows (14 in the real file) with a logged count. The
truth file records the SHA-256 of the synthetic CSV, so with any other input the recovery checks and
figure 12 are skipped automatically. This was tested: the whole pipeline ran on the real file in quick
mode with no code change.

## Model

For injection i in run r on day d:

```
eta = alpha[fluid] + beta[fluid] * Ts + gamma[mode] + kappa[article]
      + delta_V * lnv + sum_k theta_k N_k(lnv) + delta_Ta * Ta + delta_P * P + u[run] + w[day]
P(ignite) = F(eta), F logistic (logit link) or standard normal (probit link)

Ts = (duct_temp_F - 1000) / 100     lnv = log1p(vel_fts)
Ta = (air_temp_F - 120) / 100       P = air_press_psia - 14.4
```

Spray and high realism are the reference levels. `N_k` are the non-linear columns of a natural cubic
spline in lnv with knots at log1p of 0, 1, 4 and 11 ft/s (`mhsit/splines.py`, ESL eqs. 5.4 and 5.5),
so the velocity effect is linear beyond 11 ft/s. Their coefficients get a shared shrinkage prior
theta ~ N(0, tau). If the data show no curvature, tau shrinks and the effect becomes linear.

Three models are compared: a pooled GLM (statsmodels, no random effects, velocity linear), a mixed GLM
(the GAMM without the spline columns) and the GAMM. The Bayesian models are fitted under both links.

Thresholds (`mhsit/thresholds.py`). Conditional on zero random effects,
`T_q = 1000 + 100 * (F_inv(q) - a(x)) / beta`. Marginal over runs and days, the design version, solves
`E[F(a + beta * Ts + e)] = q` with `e ~ N(0, sigma_run^2 + sigma_day^2)` per posterior draw, using
40-node Gauss-Hermite quadrature and Brent's method. Each T_q is reported as the posterior median, the
one-sided 95% lower bound (5th percentile, the safety number) and the 95th percentile, per link and
averaged over links with LOO stacking weights.

Support and refusal (`mhsit/support.py`). Scaled distance to every tested run of the same fluid and mode,
with scales 2 ft/s, 3 psia and 100 F. Labels: interpolation (nearest distance at most 1 and at least 3
runs within 1), weak (nearest at most 2), extrapolation. Status is `refused` when the T50 interval is
wider than 100 F, a lower bound falls below the fluid's Safe Design Temperature, or a printed threshold
is outside 0 to 2000 F. A `fluid_temp_F` more than 20 F from 80 F forces `extrapolation` with the
message "fluid temperature not varied in source data".

Validation (`mhsit/validate.py`). Group K-fold by test day (K = 10). Held-out injections are predicted
with the marginal probability. Decision rule, fixed in advance: keep the mixed GLM unless the GAMM's
mean held-out log loss (link-averaged) is lower by more than one standard error of the GAMM's fold losses.
`report_model: auto` then uses the winner for the per-run tables and figures 7, 8 and 10.

## Changes from the brief, and why

Each change is in `config.yaml` with the brief's value next to it.

1. **Sampler: 2,000 tune and 3,000 draws, not 1,000 and 1,000.** With 1,000 and 1,000 the largest R-hat
   was 1.01 to 1.03, so the pipeline failed its own R-hat check. With the new settings all four fits sit
   below 1.005.
2. **Wider priors on the fixed effects.** Every fixed effect is in logit units, which are (shift in F) x
   beta / 100. With beta about 4.5, one logit unit is only 22 F. Under the brief's N(0, 1) on gamma and
   kappa, a 120 F drip shift is 5 prior SDs out. The posterior escapes the penalty by shrinking beta,
   which shrinks every effect at once, and the ignition band s came out 15 to 30% too wide. A profile
   likelihood confirmed the data alone put s near 23 F while the brief's priors pulled it to 26 to 29 F.
   New scales: gamma and kappa 5, delta_V and delta_Ta 5, delta_P 2.
3. **alpha is sampled through t_base**, the Ts where alpha + beta * Ts = 0, so alpha = -beta * t_base with
   t_base ~ N(0, 3) (1000 F +/- 300 F). Ts is centred at 1000 F, far from most thresholds, so alpha and beta
   were strongly correlated and one fit took 14 minutes. Same likelihood, different prior on alpha.
4. **Run and day effects sum to zero** (`ZeroSumNormal`). This removes the ridge between the fluid intercepts
   and the mean random effect that kept R-hat high.
5. **Spline columns are made orthogonal to [1, lnv] and whitened**, not just standardised. Raw columns are
   correlated with lnv, so delta_V and theta traded off and the GAMM probit fit had 252 divergences. Same
   function space and still linear outside the knots. delta_V is now exactly the linear part.
6. **Synthetic search.** The brief's literal rules give median run length 7, about 1% one-sided runs and
   2,450 rows, outside its own targets. Three settings bring it inside them: start offset U(20, 140) not
   U(60, 200), an operator start error N(0, 90 F) and a 5% chance of abandoning a run after any injection.
   The start also aims at the threshold implied by the test conditions, not the run's true threshold. The
   brief's rule includes the unknowable run and day effects, which leaks the latent run effect into the
   design and biased the fitted run SD low (13 F against a true 20 F). Setting `start_reference: true`,
   `start_offset_F: [60, 200]` and zeros restores the literal rule.
7. **Cross-validation link average uses equal weights.** Stacking weights would need LOO on every fold.
8. **Python 3.13** was used because 3.11 is not installed on this machine.

## Results on the synthetic data

Synthetic data against the real file: 1,968 rows (target 1,800 to 2,000), 363 runs (target 300 to 360,
3 over at this seed, expected 333), 47.9% ignited, median run length 6, 25.6% one-sided runs, step after
ignition -50 F, within-run correlation 0.79 (real 0.80).

Convergence of the full fits: largest R-hat 1.0047 (mixed GLM logit), 1.0044 (mixed GLM probit),
1.0043 (GAMM logit) and 1.0039 (GAMM probit). Smallest bulk ESS 640. Divergences: 0, 0, 13 and 70 out
of 12,000 draws.

Model comparison (held-out days, mean log loss +/- 1 SE):

| Model | Logit | Probit | Link average |
| --- | --- | --- | --- |
| Pooled GLM | 0.4516 +/- 0.0177 | 0.4527 +/- 0.0174 | |
| Mixed GLM | 0.4515 +/- 0.0195 | 0.4524 +/- 0.0197 | 0.4519 +/- 0.0196 |
| GAMM | 0.4528 +/- 0.0196 | 0.4537 +/- 0.0200 | 0.4532 +/- 0.0198 |
| Random forest | 0.5787 +/- 0.0053 | | |

Verdict: mixed GLM preferred. The GAMM does not improve log loss (-0.0013 against a one-SE threshold of
0.0198), tau shrinks to 0.05 to 0.09 and the posterior probability that velocity never lowers the
threshold up to 11 ft/s is 1.00. This is the right answer, because the synthetic velocity effect is
exactly linear in log1p(V). Every held-out run's lowest ignition sits at or above its predicted T01 lower
bound (100%), and 95% sit above the T10 lower bound.

Pooled GLM against the GAMM, JP-8 spray at 1 ft/s, 14.4 psia, 120 F:

| | T50 | T01 median | T01 lower bound |
| --- | --- | --- | --- |
| Pooled GLM (logit) | 1,165 F | 976 F | |
| Pooled GLM (link average) | 1,166 F | 989 F | 960 F |
| GAMM, conditional | 1,158 F | 1,058 F | 1,043 F |
| GAMM, marginal | 1,158 F | 1,015 F | 996 F |

The pooled fit flattens the S-curve (s about 40 F against 25 F), so its T01 sits 70 to 80 F below the
GAMM's conditional value. That is the brief's finding in direction but not in size. The synthetic truth
has exactly the model's mean structure, so the only thing the pooled model misses is the 36 F of run and
day spread. On the real data the gap is far larger: a quick-mode run on `appendixA_clean.csv` gave a
pooled T01 of 287 F with a lower bound of -112 F (status `refused`), against 985 F from the mixed GLM.
Quick-mode fits are not converged, so treat those real-data numbers as indicative only.

Parameter recovery (`model/parameter_recovery.csv`, figure 12): 14 of 18 quantities inside their 90%
interval. sigma_day is inside (35 F, interval 28 to 44, truth 30). sigma_run, the velocity, air
temperature, mode and article shifts and all five baseline T50s are inside. The pressure effect is just
outside (-9.3 F per psia against -12). **The brief's check that the true s falls inside the 90% interval
for at least 4 of 5 fluids fails: 2 of 5.** All five fitted s sit near 24 to 26 F, while the truth runs
from 18 to 26 F. Two reasons:

- Thermocouple noise (SD 12 F) widens the observable band to about 19, 21, 23, 25 and 27 F. The note column gives these.
- The model shares condition, run and day effects across fluids in logit units, so their size in F scales with each fluid's s. The synthetic truth shares them in F. Every test day mixes fluids, so the shared day effect pulls the five s values together. At this seed the five fitted values also average about 2 F above the expected 23.4 F.

A check across four other seeds with all five true s set to 22 F gave mean fitted s of 23.2, 24.3, 22.6
and 23.2 F against an expected 23.0 F. So the model is not biased when its structure matches the truth.
If fluids differ in band width, effects in degrees F rather than logit units (the latent-threshold form
P = F((T - T*(x) - u) / s)) would match the physics better. That is a change to the agreed model, so it is
left as an open item.

## Outputs

Every output goes under `../data/output/`: tables in `numerical/mhsit_gamm/`, figures in `visual/mhsit_gamm/`.
The threshold-scale variant (`threshold_variant/config.yaml`) writes to `mhsit_gamm_threshold/` instead.
Paths below are relative to `numerical/mhsit_gamm/`. Data keyed by run or by day goes in exactly two places.

`per_run/per_run.csv`, one row per run:

- run_id, date, article, fluid, mode, spray_dir, location, flow, nominal and mean measured velocity, pressure and air temperature
- n_inj, n_ign, lowest_ign_F, highest_noign_F, bracket_type (two-sided, never-ignited, always-ignited), n_inversions (no-ignitions hotter than the lowest ignition)
- u_run_mean_F, u_run_sd_F: fitted run effect as a threshold shift in F with the fluid's beta. Positive means the run needed a hotter duct. u_run_link names the link used
- T50_cond_med_F, T10_cond_med_F, T01_cond_med_F: conditional on this run's own run and day effects
- T50_marg_med_F, T50_marg_width_F, T10_marg_lb95_F, T01_marg_lb95_F, T001_marg_lb95_F: marginal and link-averaged
- support_nearest_dist, support_label, status, status_message, reported_model
- cv_fold, cv_logloss, cv_lowest_ign_above_T10_lb, cv_lowest_ign_above_T01_lb: reported model, link average
- synthetic only: true_T_star_F, true_u_run_F

`per_day/per_day.csv`, one row per test day: date, n_runs, n_inj, n_ign, ign_rate, fluids,
w_day_mean_logit, w_day_sd_logit, w_day_mean_F, w_day_sd_F (F at each draw's median beta over fluids),
cv_fold, cv_logloss, cv_brier, cv_mean_pred, cv_obs_rate, cv_frac_runs_covered_T01 and, synthetic only,
true_w_day_F.

`per_run/injection_predictions.csv`: held-out marginal probability of every injection for every
model and link, keyed by run_id and seq_in_run. Used for figure 9.

Model artefacts in `model/`:

| File | Contents |
| --- | --- |
| `summary_<model>_<link>.csv` | ArviZ posterior summary (90% HDI) or, for the pooled GLM, MLE with naive SEs |
| `model_comparison.csv` | CV log loss, SE, Brier, T10 and T01 coverage, LOO, stacking weights, R-hat, ESS, divergences, tau, P(velocity monotone), decision verdict |
| `cv_fold_metrics.csv`, `cv_day_metrics.csv`, `cv_fit_diagnostics.csv` | the same metrics per fold and per day for every model, and R-hat of every CV fit |
| `threshold_queries.csv` | example queries with every output field: T_q per link and averaged, F and C, support, status, P(ignition) at the operating point |
| `velocity_effect_grid.csv` | velocity effect in F against ft/s, total and linear part, for both Bayesian models and links |
| `partial_effects_grid.csv` | T50 and T01 per fluid as velocity, pressure or air temperature varies from baseline |
| `operating_point_curves.csv` | T50, T10 and T01 against velocity at the configured operating point, for figure 8 |
| `parameter_recovery.csv` | synthetic only: truth, posterior median and 90% interval |
| `config_resolved.yaml` | the config actually used |
| `cache/` | pickled fits and CV results for `--reuse-cache`, about 200 MB, not in git, safe to delete |

Figures in `../data/output/visual/mhsit_gamm/`, each as PNG (dpi 160) and SVG: fig1_staircase, fig2_coverage, fig3_hist,
fig4_aligned, fig5_corr, fig6_velocity_effect, fig7_partial_effects, fig8_operating_point,
fig9_calibration, fig10_random_effects, fig11_model_comparison and, synthetic only, fig12_recovery.

## Open items

- **Safe Design Temperatures.** Every `sdt_F` in `config.yaml` is null. Fill them from Clodfelter (1990) Figure 17. Until then the SDT refusal rule is off.
- **Support scales.** 2 ft/s, 3 psia and 100 F are an engineering judgement. The report must state them, and Rolls-Royce should agree them.
- **Refusal width.** 100 F is a placeholder for the interval width a Rolls-Royce engineer can still act on.
- **Fluid temperature.** It was never varied in the source data (fluid injected at about 80 F). The tool flags any query more than 20 F away as extrapolation and does not model the effect. The Rolls-Royce kerosene curves could supply it later.
- **JP-8 against Jet A-1.** Rolls-Royce must confirm whether JP-8 results can stand in for Jet A-1 kerosene.
- **Effects in degrees F.** See the parameter recovery section. Worth testing on the real data before the model is frozen.

## Layout

```
mhsit/        config, io, synth, splines, models, thresholds, support, validate, summaries, figures, run_all
tests/        pytest suite
config.yaml   every setting, including the synthetic truth
threshold_variant/config.yaml   the same with effect_scale: threshold

../data/input/numerical/synthetic/    synthetic CSV and truth JSON
../data/output/numerical/mhsit_gamm/  per_run/ and per_day/ tables, model/ artefacts and cache
../data/output/visual/mhsit_gamm/     PNG and SVG figures
```
