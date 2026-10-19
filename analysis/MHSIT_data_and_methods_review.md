# MHSIT: available data, probability evidence and modelling choices

16 October 2026

## Main recommendation

Use the individual fire/no-fire observations in INSANEDOC as the main probability evidence, once their transcription and experimental metadata have been checked. Compare a penalised logistic model, a modest binomial GAM and a Bayesian hierarchical threshold model. The digitised presentation curves are useful for boundary interpolation and checks against published behaviour, but cannot identify an ignition-probability curve on their own.

My preferred eventual combination is a hierarchical model for the location of the ignition transition, a parsimonious model for its width, and an explicit treatment of measurement error and source differences. Start with a simple transition width; the dataset may not support a flexible width function. A physical model can later supply the mean trend if cross-study validation shows that it transfers.

## 1. What is the project actually asking for?

The original introduction asks for a tool to interrogate existing hot-surface ignition results for preliminary design and root-cause analysis. It proposes entering surface temperature, fluid temperature, air velocity, air pressure and air temperature, and displaying an operating point against an interpolated ignition boundary. The compressed modelling summary correctly emphasises traceability, interpolation, uncertainty, experimental support and usability.

The present probability question extends that objective. It should be phrased as:

> For a specified fluid, apparatus/leak scenario and observation window, what is the probability of ignition at this surface temperature and these surrounding conditions? How uncertain is that probability, and what temperatures correspond to selected probability levels?

This differs from predicting a single reported MHSIT. It also differs from estimating an aircraft fire probability per flight hour.

## 2. How much data is available?

The original collection contains **44 files**: 17 PDFs, five Word documents, eight text datasets, 11 PNGs, one JPEG, one Markdown summary and one ZIP. Document count is not experimental sample size. All PDF/Word files have searchable text extractions; focused substantive review prioritised the brief and experimental/methodological material rather than every page of the long regulatory compilations.

### INSANEDOC

- Johnson, Roth and Moussa, *Hot Surface Ignition Tests of Aircraft Fluids*, AFWAL-TR-88-2101, November 1988.
- **244 PDF pages**. Appendix A is **53 pages**, PDF pages 143–195, printed A-1–A-53.
- Five fluids: JP-4, JP-8, MIL-H-5606, MIL-H-83282 and MIL-L-7808.
- Two broad apparatus families: simple-duct tests and a high-realism F-16 nacelle/F100-component arrangement.
- Appendix rows include air velocity, air temperature, air pressure, initial duct temperature, fire/no fire and ignition delay when available. Fluid, injection mode/location and dates are embedded in headings.
- Clodfelter's later paper describes the current investigation as approximately **1,500 individual tests**. This is an author-reported approximation, not an exact audited count of the appendix.
- I recovered **1,208 complete numerical rows** with a strict text parser, 142 under simple-duct and 1,066 under high-realism headings. Five implausible air-temperature transcriptions are flagged. The exploratory numerical summaries below use **1,203 rows**, including 497 fires and 706 non-fires. These are **incomplete, provisional extraction counts**, not the total or an independent sample size.

The scan has substantial text-layer errors, including two pages with almost no existing machine-readable text. Two OCR passes cover every appendix page, but their automated row candidates still contain omissions and alignment errors. Full appendix verification remains necessary before fitting; no claim of an exact total or complete clean trial table is warranted yet.

The root INSANEDOC and the copy under `Work data and outlines ` are byte-identical. Count them once. The two local renderings of Clodfelter's 1990 paper are also the same study; it reuses this experimental programme rather than providing a new independent cohort.

### Digitised presentation curves

There are **740 coordinates on eight boundary curves**:

| Sweep | Nominal setting | Coordinates |
|---|---|---:|
| Pressure | 100 kPa | 100 |
| Pressure | 180 kPa | 100 |
| Pressure | 250 kPa | 70 |
| Pressure | 55 kPa | 70 |
| Air temperature | 20 C | 100 |
| Air temperature | 200 C | 100 |
| Fluid temperature | 25 C | 100 |
| Fluid temperature | 100 C | 100 |

These are graph coordinates, not 740 independent injections. The original number of injections, repeats and statistical meaning of the illustrated boundary are not specified by the digitised files. Eight curves are not necessarily eight statistically independent experiments either; they share a source and apparatus.

The ZIP contains two 100-row CSVs and an interpolation script. Both CSVs reuse the air-temperature curves. All 200 original coordinate pairs can be matched after unit conversion and reordering; temperature cleaning changes nine values on the 200 C curve and one on the 20 C curve, by at most 0.040 C and 0.013 C respectively. This is preprocessing, not additional experimental evidence. The script uses shape-preserving interpolation in velocity and linear interpolation between the two air-temperature settings, over their shared velocity range of approximately **1.408–10.193 m/s**.

### Coverage is sparse in combinations

The figures are largely one-factor sweeps. Four pressures and two levels each of air and fluid temperature do not create a factorial dataset with every combination. Injection location also differs between figure families. A full model with pressure × velocity × air temperature × fluid temperature interactions is not identifiable from these curves without substantial assumptions.

INSANEDOC offers more trial-level information, but Section 6.2 explicitly says fluid temperature was not formally studied. Near-ambient fluid temperature is not a measured varying predictor in its appendix. Do not invent a fluid-temperature column and fit an effect to it.

## 3. Source, increments and measurement limits

### Data source

This is **historical, controlled experimental engineering data**, accessed through scanned technical reports, plus **secondary digitisation of published graphs**. It is neither an operational fleet sample nor a regularly sampled time series. It was collected to locate ignition boundaries using selected conditions and an adaptive procedure, rather than to estimate natural exposure frequencies.

The 1988 test programme logs temperatures and pressures before fluid injection. Its MHSIT is an **initial duct temperature**, not necessarily the local temperature at ignition. Selected figures show time histories, but Appendix A supplies trial summaries rather than the underlying continuous recordings.

The graph curves concern kerosene (D Eng RD 2494) contacting a tunnel floor. The bleed-duct report concerns different named fluids, geometry, surface heating and delivery. The local NIOSH paper uses other fuels and metals. These can inform model structure, but their numerical probabilities cannot be transferred unchanged.

### Experimental increments

Section 3, PDF pages 63–66, normally lowers duct temperature by **50 F = 27.8 C**, keeping other settings nominally constant. At a non-igniting level it repeats until three non-ignitions have been obtained. It reports the lowest ignition temperature above that stopping level as MHSIT.

Nominal velocity sweeps commonly use **0, 1, 2, 4, 6, 8 and 11 ft/s**, although the appendix contains measured deviations and additional conditions. Some entries reach about **26.19 ft/s = 7.98 m/s**; this value was checked visually on PDF page 169. Do not truncate real measurements to the nominal test matrix. Pressure levels are roughly 5, 10, 14.4 and 20 psia (34.5, 68.9, 99.3 and 137.9 kPa). Air-temperature levels are roughly 120, 300 and 600 F (48.9, 148.9 and 315.6 C), again with actual measurements varying.

The report estimates duct-temperature measurement uncertainty of about **±25 F = ±13.9 C**. With the 50 F search step, the stated MHSIT uncertainty becomes approximately **−75/+25 F = −41.7/+13.9 C**. This is an asymmetric experimental uncertainty allowance, not a reported standard deviation or a 95% confidence interval. Do not directly enter 41.7 C as a Gaussian residual SD.

Air pressure and velocity are coupled by facility capabilities: the standard high-pressure ram tests need about 11 ft/s, whereas low-pressure altitude tests use about 2 ft/s. This confounds pressure with velocity and makes unsupported combined-condition predictions particularly weak.

### Digitisation increments and units

The text datasets contain surface temperature in **C** and velocity in **ft/s**, matching the left-hand axes of the source figures. The ZIP converts ft/s to m/s using **0.3048**. Incorrectly treating the text-file velocity as m/s would inflate speeds by a factor of about 3.28.

Median successive temperature changes along the digitised files range from **1.21 to 3.06 C**. They are irregular, with duplicate/near-duplicate coordinates and occasional reversals. Those gaps describe tracing density, not the original experimental temperature step. Many decimal places represent coordinate extraction precision, not thermometer accuracy. One low-resolution figure has inconsistent pressure-unit text; original-publication verification is required before treating every caption value as definitive.

## 4. Distributions and standard deviations

### Directly measured coordinate summaries

These statistics describe the supplied curve coordinates. The sample SD measures their spread along the drawn line; it is **not ignition variability**.

| Curve | Surface temperature mean ± sample SD, C | Velocity mean ± sample SD, m/s | Pearson r(T,V) |
|---|---:|---:|---:|
| Pressure 100 kPa | 453.1 ± 77.8 | 3.56 ± 2.55 | 0.878 |
| Pressure 180 kPa | 374.9 ± 42.4 | 5.35 ± 2.82 | 0.912 |
| Pressure 250 kPa | 351.9 ± 29.9 | 4.65 ± 2.05 | 0.990 |
| Pressure 55 kPa | 451.4 ± 57.1 | 0.44 ± 0.17 | 0.956 |
| Air 20 C | 434.0 ± 75.2 | 3.77 ± 2.91 | 0.914 |
| Air 200 C | 431.5 ± 69.6 | 7.81 ± 4.41 | 0.941 |
| Fluid 25 C | 453.5 ± 75.7 | 4.15 ± 2.66 | 0.971 |
| Fluid 100 C | 460.9 ± 74.0 | 3.45 ± 2.52 | 0.890 |

Across the 740 coordinates, surface temperature spans **266.1–560.4 C**, and converted velocity spans **0.014–15.120 m/s**. These extrema belong to different curves; they do not define a fully tested rectangular input domain.

### Preliminary trial-level summaries

The following are exploratory descriptions of the **1,203 screened, parsed rows**. They are subject to incomplete extraction and uncorrected transcription errors; neither the pooled mean nor range should define a safety limit.

| Feature | Mean | Sample SD | Median | Observed range |
|---|---:|---:|---:|---:|
| Initial surface temperature, C | 570.1 | 121.2 | 593.3 | 195.0–848.3 |
| Air velocity, m/s | 1.209 | 1.184 | 0.616 | 0–7.983 |
| Air temperature, C | 83.5 | 72.7 | 53.9 | 20.0–355.0 |
| Air pressure, kPa absolute | 99.06 | 13.31 | 99.08 | 32.82–141.89 |
| Recorded ignition delay, s (486 records) | 5.36 | 4.70 | 4.50 | 0.4–43.0 |

The 497/1,203 fire fraction, about **41.3%**, is a fraction in an adaptively selected test sample. It is not the probability of ignition in service, or at a generic operating condition. Delay is available only for a subset of fires; non-ignition is not a delay of zero.

### Distributional interpretation

- **Fire/no fire:** binary. Conditional Bernoulli data, or binomial counts for genuinely matching repeated conditions. A normal-response model is inappropriate for this outcome.
- **Pressure:** strongly concentrated near atmospheric pressure, with smaller test clusters at low/high pressure; not a representative normal operating distribution.
- **Air temperature:** a mixture of chosen temperature regimes, with high-temperature runs producing a long upper tail. A pooled Gaussian description is inadequate.
- **Velocity:** clustered near selected levels, with many low-velocity trials and fewer high-speed observations; right-skewed in the parsed subset.
- **Initial surface temperature:** an adaptive staircase and mixture across fluids and apparatus. Its histogram is partly a record of the search algorithm.
- **Delay:** non-negative and right-skewed; event-free trials have an observation/censoring limit, not a measured ignition delay.
- **Fluid, apparatus, leak mode, location, heating, baffles:** categorical, with uneven replication and confounding.
- **Digitised coordinates:** their distributions depend on where the operator traced and how densely they sampled the figure.

Neither logistic regression nor a binomial GAM requires normally distributed input features. Normality testing all predictors is not a prerequisite. Standardisation may help fitting, but does not make a design-selected distribution a fleet exposure distribution.

## 5. Autocorrelation and correlation

### What can be said about autocorrelation?

For the digitised curves, the row-lag-one correlation is **0.99954–0.99990 for temperature**, and **0.99444–0.99990 for velocity**. This is almost inevitable when neighbouring coordinates follow a smooth line. It diagnoses dependence in the representation, not a physical time-memory process. The raw files contain no regular timestamps, so these numbers cannot be interpreted as temporal ACF values.

Appendix A has experimental sequence, dates and shared batches, but not a uniform time grid. Temperature is deliberately moved down a staircase and repeats share hardware and preparation. High serial similarity of raw temperatures would therefore be expected even if trial errors were independent.

After rebuilding series identifiers, fit a conditional model and inspect **within-series residual dependence** and prior-fire effects. Compare a day/series random intercept against an additional serial term if the residuals warrant it. Use whole-series validation and uncertainty resampling. Do not apply a stationary AR(1) correction to all rows merely because adjacent temperatures are similar, or infer an effective sample size from the curve-coordinate ACF.

### Correlations that are currently measurable

Within each digitised curve, temperature and velocity have **Pearson r = 0.878–0.990** and **Spearman rho = 0.99853–0.99999**. These are strong, almost monotone boundary associations. They do not establish the causal effect of airflow at fixed temperature and other conditions.

Pooled across all coordinates, the temperature–velocity correlation falls to **0.530**. Pressure–surface-temperature is **−0.447**, while air-temperature–surface-temperature is about **+0.016**. The near-zero latter value does not contradict the air-temperature effect: the two curves were traced across different velocity supports and with selected sampling densities. These pooled values are unsuitable effect estimates.

For the preliminary parsed trial subset:

| Pair | Exploratory Pearson r |
|---|---:|
| Pressure – velocity | +0.345 |
| Air temperature – initial surface temperature | −0.425 |
| Velocity – initial surface temperature | +0.256 |
| Initial surface temperature – fire indicator | +0.059 |

These combine different fluids, configurations and the adaptive search. The small pooled temperature–fire association is a warning about mixing strata, not evidence that temperature barely matters. Estimate conditional relationships within fluid/scenario or with explicit hierarchical adjustments. For categorical variables, use stratified event rates and model contrasts rather than meaningless correlations of arbitrary integer codes.

Do not impose a universal monotone airflow effect. INSANEDOC and later ventilation experiments describe competing mixing, cooling, oxygen-supply and residence-time effects. Surface-temperature monotonicity can be useful within a demonstrated regime, but boiling/geometry changes should be checked before forcing it globally.

## 6. What exactly does “a probability for MHSIT” mean?

Three quantities must stay separate:

1. **Ignition probability:** p(Ts,x) = P(fire within the specified observation window | initial surface temperature Ts, conditions x, fluid and leak scenario).
2. **Temperature at a chosen probability:** T_alpha(x), where p(T_alpha,x) = alpha. T10, T50 and T90 describe a transition; T50 is not an acceptable safety target merely because it is easy to estimate.
3. **Uncertainty about either estimate:** a confidence/credible interval for p or T_alpha. A 95% interval for a threshold does not mean a 95% ignition probability.

Historical MHSIT is a **protocol-defined statistic**: the lowest observed ignition above a stopping level. It is not automatically T0, T1 or T50. Three observed non-ignitions are not proof of zero risk. At a prespecified fixed condition, assuming independent identical Bernoulli trials, zero fires in three gives an exact one-sided 95% upper bound of:

`1 - 0.05^(1/3) = 0.632`.

For ten non-ignitions the same bound is about 0.259. These examples explain the information limit; they are not confidence guarantees for a temperature selected by an adaptive stopping search. The likelihood or uncertainty simulation must preserve the actual testing protocol where it matters.

Even 1,500 independent trials **all at one condition** with zero fires would only give an upper bound of about 0.002. This collection spreads trials across many conditions. To obtain an upper bound below 1% from zero fires at a fixed condition needs 299 independent trials; below 0.1% needs 2,995. A fitted model can output smaller numbers, but those tail values rely heavily on its link function, sharing assumptions and extrapolation.

A defensible threshold output is therefore a selected probability level plus its uncertainty and experimental support. For example, within a validated monotone regime, define a conservative temperature as the highest temperature where an upper uncertainty bound on p remains below a chosen alpha. If no tested temperatures satisfy that criterion, report that no supported threshold has been established. The choice of alpha is an engineering requirement, not a quantity the data select automatically.

## 7. Research precedents

### Clodfelter (1990): the direct historical engineering framework

[SAE paper, DOI 10.4271/901950](https://saemobilus.sae.org/papers/hot-surface-ignition-aircraft-safety-criteria-901950). Local source: `References/Clodfelter-HotSurfaceIgnition-1990.pdf`, especially printed pp. 536–537, PDF pp. 17–18.

The paper combines minimum temperatures, experimental uncertainty and an additional engineering margin to propose design temperatures. Its probability table is described as based on a partly subjective assessment of roughly 1,500 tests, other studies and accident experience. Figure 18 applies to ambient air/fluid conditions and zero airflow. This is a precedent for combining evidence and judgement, not for claiming rare-event probabilities are statistically identified by those tests. No fitted rare-tail likelihood or uncertainty interval is supplied for the table.

### Colwell and Reza (2005): binary trials to a logistic probability curve

[Fire Technology paper, DOI 10.1007/s10694-005-6388-6](https://link.springer.com/article/10.1007/s10694-005-6388-6). Local source: `References/Ignition of Automotive and Aviation Fluids Colwell.pdf`.

Over 2,500 tests covered 14 fluids on a horizontal hot plate in quiescent air. They recorded ignition as 1 and non-ignition as 0, fitted `p(T)=logistic(b0+b1*T)`, and reported probability-temperature levels with confidence bounds and grouped goodness-of-fit checks. Repeated mixed outcomes identify the transition width. The statistical strategy transfers to this project; fitted coefficients do not transfer directly to ventilated ducts and different leak configurations.

### Tang and colleagues (2022): ventilation and metal-specific logistic curves

[NIOSH full text, DOI 10.1007/s42461-022-00609-w](https://pmc.ncbi.nlm.nih.gov/articles/PMC9434596/). Local source: `References/NIOSH ignition study.pdf`.

About 3,000 tests examined three fuels, three metals and four ventilation speeds, with at least ten trials per temperature setting. Binary outcomes were fitted with logistic curves for each scenario; T50 and confidence intervals supported comparisons. This closely matches the desired probability workflow and shows why material and airflow belong in the conditioning variables. Its mining fluids, plate setup and multi-drop test definition differ from the aircraft programme.

### Ulcay (2020): directly tests the weaknesses of the historical protocol

[Purdue dissertation, DOI 10.25394/PGS.12252905](https://hammer.purdue.edu/articles/thesis/EXPERIMENTAL_INVESTIGATION_AND_MODELING_OF_MINIMUM_HOT_SURFACE_IGNITION_TEMPERATURE_FOR_AVIATION_FLUIDS/12252905). Local source: `References/PhD expansion on modelling MHSIT.pdf`, especially pp. 49–53, 63–67 and 75–76.

The study uses smaller temperature steps and repeated injections to estimate partial ignition probabilities, then develops an energy-balance/ignition-delay model with empirical constants. Increasing repeats materially changes estimated low-end thresholds. It also documents a roughly 40 K discrepancy when fitting S-curves to very limited low-probability points. This supports a physical/statistical hybrid while warning that a curve fitted near the transition is not automatically reliable in its lower tail. Its own MHSIT convention differs from Johnson's and must be reconciled.

### Baker (2015): a useful analogy from structural safety

[Author's paper](https://www.jackwbaker.com/Publications/Baker_(2015)_fragility_fitting_EQS_final.pdf).

Structural analyses yield failure/no failure at controlled load levels. Baker fits fragility curves using binomial maximum likelihood for repeated fixed-intensity analyses and censored likelihoods when tests stop before failure. The transferable lesson is to match the likelihood to how observations were generated. It is a methodological analogy, not evidence that ignition follows a lognormal threshold distribution.

Most directly comparable papers estimate probabilities within tested conditions or extend a parametric curve into its tails. They do **not** establish that wide extrapolation across untested geometry, pressure and fluid combinations is safe. The distinction between interpolation, tail extrapolation and a change of apparatus should remain explicit.

## 8. Candidate models, drawbacks and ways to address them

| Candidate | What it would use and produce | Main drawbacks | Useful response to those drawbacks |
|---|---|---|---|
| Penalised logistic or probit regression | Real binary trials; p(Ts,x), then inverse probability temperatures | Simple log-odds shape; separation with sparse/all-zero cells; confounded predictors; unsupported tails | Shrinkage or bias reduction; a few preselected interactions/splines; model source/series; compare logit/probit tails and grouped calibration |
| Binomial GAM / GAM with random effects | Binary trials or matched binomial counts; smooth nonlinear conditional effects | Overfitting sparse combinations; concurvity; additivity can miss interactions; edge behaviour; monotonicity not automatic | Low basis sizes; penalisation; fluid/scenario effects; only supported interactions; series random effects; constrained temperature smooth within validated regimes |
| Bayesian hierarchical threshold/location-scale model | Binary trials; threshold location, transition width and posterior uncertainty | Prior sensitivity; location/width confounding; sparse groups; more computation; strong assumptions if borrowing across apparatus | Simple width at first; partial pooling within justified groups; explicit source offsets; prior/predictive checks; leave-study-out tests; sensitivity analyses |
| Gaussian-process classification | Binary trials; nonlinear probability surface with posterior uncertainty | Kernel-driven extrapolation; weakly supported multidimensional inputs; cost; monotonicity and calibration not guaranteed | Use a small input set; informative mean function; source effects; sensitivity to length scales; local support checks; validate whole groups |
| Boundary spline or GP regression, with protocol/measurement model | Digitised boundary estimates and documented threshold summaries | A boundary alone does not identify transition width or a probability level; pseudoreplication; uncertain source quantile | Use for the existing interpolation tool; weight at curve/study level; quantify extraction error; only convert to probabilities with compatible repeated trial evidence |
| Survival/time-to-ignition model | Ignition delays plus verified observation windows for no-fire trials; p(fire by time tau) | Appendix windows/delays imperfect; non-ignition can mean mixture cannot ignite; initial Ts changes during exposure | Verify censoring times; consider cure-fraction or discrete-hazard models; keep scenario/duration effects; defer until records support it |
| Physical mean + statistical residual | Heat-transfer/residence-time/ignition-delay structure with binary trial calibration | Unmeasured local fields and parameters; discrepancy may absorb wrong physics; portability not assured | Use physics as a prior/mean, not unquestioned truth; propagate parameter uncertainty; validate withheld geometries; start with a simpler empirical model |

All methods inherit missing-variable and apparatus limitations. A more flexible learner cannot recover absent fluid-temperature experiments or identify pressure effects separately from airflow when the design does not separate them.

### Logistic baseline

An initial model could use a surface-temperature effect, fluid/scenario indicators and a small set of velocity, air-temperature and pressure terms. Inspect overlap of fires and non-fires within each scenario before choosing interactions. Allow regularisation to stabilise small cells. Do not choose it solely because it matches a previously published equation.

Its role is to establish an interpretable probability baseline and reveal whether more complexity improves withheld-series performance. A spline-augmented logistic model is already quite flexible; logistic regression need not mean every predictor effect is a straight line.

### Binomial GAM

Use a **binomial/logit GAM**, not a Gaussian GAM for the binary outcome. A compact starting specification is:

`logit(p) = fluid/scenario effects + beta_s*Ts + s(V) + s(Tair) + s(log(P)) + b_series`.

Add a small temperature–velocity interaction if the trial design supports different transition shapes. The `b_series` term addresses shared experimental conditions. Do not put a flexible smooth on a predictor represented by only two independent settings and claim its shape was learned. A Gaussian GAM fitted to reported MHSIT can estimate a boundary, but its predictive interval is not an ignition probability curve.

### Preferred hierarchical formulation

Within a regime where ignition probability increases with initial surface temperature:

`Y_i ~ Bernoulli(p_i)`

`p_i = logistic((Ts_true_i - mu(x_i, fluid_i, scenario_i, study_i, series_i)) / sigma_i)`

Here `mu` is the conditional T50, modelled using a restrained spline/GAM or physical mean. Positive `sigma` controls how gradually the probability rises. Begin with a shared or fluid/scenario-specific sigma; a flexible `sigma(x)` needs considerably more local repetition.

Then:

`T_alpha(x) = mu(x) + sigma(x) * log(alpha/(1-alpha))`.

Posterior draws produce intervals for both probability and T_alpha. Surface-temperature measurement error should be modelled separately, with an instrument/day component if appropriate. The report's ±25 F allowance does not establish the form of that error distribution, so compare plausible bounded/systematic alternatives.

This combines interpretable threshold locations, nonlinear effects, shared information and uncertainty. The cost is dependence on the assumed transition distribution, priors and source portability. With little local overlap, sigma and therefore low-probability temperatures will remain uncertain. A Bayesian model reports this uncertainty; it does not eliminate it.

### How to use the digitised curves in a hybrid

First establish each boundary's operational definition, repeated-test criterion and source identity. If those are unknown, use the curve as a separate interpolation/qualitative check. Do not assign it an arbitrary 50% ignition probability.

If protocol and repetition counts can be recovered, build a likelihood for the reported boundary statistic under that protocol, with digitisation and measurement error. For a deterministic latent threshold, a genuine bracket can be represented by an interval-censoring likelihood; mixed fire/no-fire outcomes do not automatically bracket such a deterministic threshold. The stochastic testing process should be modelled instead. Also avoid counting a published curve and the raw trials from which it was derived as independent evidence.

## 9. A practical investigation sequence

1. **Finish the trial table.** Reconstruct fluid, exact leak mode/location, flow rate, duration, heating method, baffles, thermocouple and day/series. Verify numbers against page images and reconcile repeat outcomes. Keep both original units and SI conversions.
2. **Choose a primary scenario.** Start with one fuel and compatible apparatus/leak mode. Treat JP-8 as related kerosene evidence, not identical to every kerosene specification or modern Jet-A. Add groups through explicit effects only when supported.
3. **Map tested combinations.** Plot support by pressure/velocity/air-temperature and categorical scenario. A bounding box alone is insufficient; being between marginal minima and maxima does not establish a tested combination.
4. **Establish baselines.** Retain the existing deterministic interpolation for the two-curve problem. Fit regularised logistic/probit models to checked raw outcomes, then compare a small GAM and the hierarchical model.
5. **Validate probabilities.** Hold out whole days/series; where feasible hold out settings and sources. Assess log loss, Brier score, calibration and uncertainty coverage, especially in the lower transition region. Use nested/grouped selection if tuning smoothness. Record errors and instability, not merely AUC or training R-squared.
6. **Inspect dependence and protocol effects.** Test whether previous ignition, date or heating method predicts residuals. Compare results after excluding suspect simple-duct configurations; the report itself raises leak concerns for some simple-duct data.
7. **Challenge tails and transfer.** Compare link functions, priors, temperature error assumptions and source pooling. Report unsupported rare tails rather than selecting the smoothest-looking answer. External papers offer a portability test, not extra interchangeable labels.
8. **Report a decision-relevant output.** Return p(fire by tau), an uncertainty interval, T_alpha with uncertainty, fluid/scenario, nearby supporting tests and whether the query is interpolation or extrapolation. Outside supported regimes, withhold a numerical safety threshold.

Use bootstrap resampling for uncertainty only at a justified independent unit, normally series/day or experimental condition blocks. If the adaptive selection process materially affects the result, simulate that process in a parametric bootstrap. Generating thousands of resampled coordinates cannot add new experimental coverage, identify a missing predictor or establish very low ignition probabilities.

The immediate methodological comparison should be **logistic baseline versus restrained binomial GAM versus hierarchical threshold model**. GP classification, survival analysis and a physical/statistical hybrid are worthwhile extensions when a specific limitation of those first models and adequate supporting data justify them.

## Local source map

Paths below are relative to the project folder. `Input data/` is in the Git repository. `Work data and outlines /` (references, minutes and notes) is kept out of it, so ask the group for a copy.

| Source | Material used |
|---|---|
| `project intro slides/` | All eight screenshots; original objective, inputs and intended engineering application |
| `Compressed modelling summary.md` | Existing project scope and priorities |
| `INSANEDOC.pdf` | Main experimental source; Section 2.3, Section 3, high-realism test matrix/results, conclusions, Appendices A/B |
| `Input data/Data from RR Video Slides/` | Eight complete text datasets and all three source figure images |
| `Work data and outlines /2 var model from pic2/2 Variables model Pic2.zip` | Both CSVs and existing prediction script |
| `Work data and outlines /Minutes/` | Team decisions and research history; distinguished from the original brief |
| `Work data and outlines /References/Clodfelter-HotSurfaceIgnition-1990.pdf` | Design margin and subjective probability framework, including visually checked Figure 18 |
| `Work data and outlines /References/Ignition of Automotive and Aviation Fluids Colwell.pdf` | Binary-response logistic analysis, repetitions and uncertainty |
| `Work data and outlines /References/NIOSH ignition study.pdf` | Controlled ventilation/material scenarios and repeated logistic probability estimation |
| `Work data and outlines /References/PhD expansion on modelling MHSIT.pdf` | Improved procedure, low-tail limitations, apparatus dependence and semi-empirical model |

Other historical studies, AGARD compilations and regulatory references are indexed in `data/source_inventory.csv` and searchable under `extracted/`. They are not assumed to add independent observations to the trial counts above.
