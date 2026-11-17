# How the report varied the experimental conditions

Source: Johnson, Roth and Moussa, *Hot Surface Ignition Tests of Aircraft Fluids*, AFWAL-TR-88-2101 (1988), the local `../INSANEDOC.pdf`. Page numbers below distinguish the PDF index from the printed page.

## The measurement procedure

Section 3, PDF pages 63–66 (printed 49–52), describes a descending-temperature experiment. The researchers selected fluid type, injection method, flow rate and duration, set the ventilation velocity/temperature/pressure, then heated the duct. After obtaining ignition, they reduced the duct temperature in nominal **50°F steps**, reinjecting with the other conditions held constant. When one injection failed to ignite, they made two more injections at that temperature. Three non-ignitions ended that condition's tests. They normally maintained ventilation conditions for 30 seconds after an injection to allow delayed ignition.

The report defines MHSIT as the lowest duct temperature that ignited **above the temperature at which three non-ignitions occurred**. It reports uncertainty of +25/−75°F, combining the nominal step and thermocouple allowance. This is not a standard deviation or a probability quantile.

Our plotted minimum is the lowest observed fire in a matched group of trials, potentially pooling dates. It is an empirical summary and does not reconstruct the complete stopping-rule sequence. A line between its points is a descriptive aid, not a fitted ignition-probability contour.

## Why the current plots are sparse

Section 4.1, PDF page 67 (printed 53), and Table 3, PDF page 68, say the simple-duct tests used JP-4 and 5606, with an 8 ml/s spray for 5 seconds. Pressure and air temperature were held **as constant as possible at 14.4 psia and 120°F**, while ventilation velocity varied from **0 to 8 ft/s**. The comparisons concerned clamp presence, hot-air versus resistance heating, and orientation. These are the tests explicitly labelled bare/clamped in the workbook.

Consequently, splitting this subset into narrow measured air-temperature bands can split up a single intended nominal condition. Splitting pressure cannot manufacture multiple deliberately tested pressure levels. The current air-temperature figures show associations with the recorded temperatures; they should not be interpreted as controlled estimates of a temperature effect. Blank duct configurations in other tests are not evidence of a bare duct and remain excluded from the bare/clamp files.

## Where the report actually varied pressure and air temperature

The high-realism test article was a different apparatus (Section 1.3, PDF page 24). Section 4.2.2, PDF page 86 (printed 72), describes systematic ventilation studies on it. Pressure conditions included approximately **5, 10, 14.4 and 20 psia**. Facility limitations coupled pressure and velocity: about **11 ft/s was needed to reach 20 psia**, whereas reaching **5 psia allowed at most about 2 ft/s**. This complicates attempts to interpret pressure independently of velocity.

PDF page 91 (printed 77) describes air-temperature conditions of **120, 300 and 600°F** for the spray study. PDF page 96 (printed 82) reports spray velocity tests at 0, 1, 2, 4, 6, 8 and 11 ft/s for 83282, but only 1, 2 and 11 ft/s for the other fluids. Coverage was therefore deliberately uneven, rather than a dense grid covering every fluid and condition. No ignition up to the facility's maximum temperature is censored evidence, not a measured finite ignition threshold.

For meaningful pressure or deliberate air-temperature comparisons, those high-realism trials should be plotted as their own test-article/configuration family. They should not be relabelled or silently mixed into the simple bare/clamp curves.

## Current reconstruction

The exploratory kNN rule has been replaced by report-guided nominal settings. See [nominal_settings_readme.md](nominal_settings_readme.md) for the current rules and status columns. Simple-duct plots use nominal velocities 1,2,4,6,8 ft/s with nominal air temperature 120°F and pressure 14.4 psia. Measured surface temperatures determine each minimum; all observations are displayed at nominal y coordinates, with actual velocities retained separately.

High-realism nearest-level candidates remain provisional until the individual series are checked. Hollow circles and lines show connected observed minima under the same nominal conditions, not independently calibrated MHSIT or ignition probability.

## High-realism workflow addition

This document was preserved from the simple-duct workflow for source context. Its simple-duct target settings do not apply to this directory. For this apparatus, use `nominal_settings_readme.md`: Tables 7–9 provide candidate pressure, temperature and velocity levels; Section 2.2.2 describes the apparatus and general injection protocol. High-realism comparisons in this directory remain provisional pending trial-series verification.
