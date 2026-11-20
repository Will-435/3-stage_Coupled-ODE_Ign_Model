# Rolls-Royce project baseline: constant 200 °C screen

This implementation reproduces the rule described by the project team from
the Rolls-Royce initiation video. The video or transcript was not available
for direct verification. This is not a verified copy of an internal
Rolls-Royce tool or a universal fluid ignition temperature.

## Rule

The baseline returns a 200 °C surface-temperature threshold for every fluid
and operating condition. Air temperature, velocity, pressure, fluid type,
and release configuration do not change it.

For classification, a temperature at or above 200 °C is flagged and a
temperature below 200 °C is not flagged. The inclusive equality convention
is an explicit implementation choice; the supplied brief did not specify it.
A flag is a screening decision, not a claim that ignition is certain.

## Run

Python 3; no third-party dependencies.

From this folder:

```sh
python baseline.py 200
python compare.py data/used_trials.csv data/heldout.csv
```

The comparison script joins trials by ID, checks that dates and outcomes
match, converts surface temperatures from °F to °C, and scores the included
held-out predictions. To reproduce the comparison, run the second command
above; it does not retrain the ODE or logistic regression.

## Included data and outputs

| File | Contents |
|---|---|
| `data/used_trials.csv` | The exact 89 JP-8 stream/location-5 experimental records used in the comparison, including observed outcomes and source references. |
| `data/heldout.csv` | Saved ODE and logistic regression predictions for the same trials, with each experiment date held out in turn; also includes the training-fold fire-rate benchmark. |
| `comparison.json` | Computed comparison metrics, including the constant fire-rate benchmark. |
| `figures/rr_heldout_comparison.png` | Chart comparing detected and missed ignitions, and correct and false flags for non-ignitions. |

![Held-out JP-8 screening comparison](figures/rr_heldout_comparison.png)

## Interpretation

All 89 JP-8 stream/location-5 trials, from eight test dates, have surface
temperatures between 476.7 and 730.0 °C. Thus the screen flags all 89:
32 observed fires and 57 observed non-fires. This dataset cannot validate
the threshold or assess the below-200 °C region. The Brier score treats the
screening flags as hard 0/1 forecasts solely for this retrospective comparison.
The 50% cutoff for the newer models is illustrative. A lower Brier score or
fewer false alarms does not establish equivalent safety: both newer models
miss observed fires at that cutoff. Compare misses and false alarms at an
agreed operating criterion before proposing any change to screening practice.

## Public context

- [EASA CS-25, Amendment 8](https://www.easa.europa.eu/sites/default/files/dfu/CS-25%20%28Amendment%208%29.pdf),
  CS 25.981 guidance, section 3.3 (Hot Surface Ignition): describes prior
  acceptance of surface temperatures not exceeding 200 °C for the fuel types
  covered by the guidance. This is corroboration for the screening context,
  not confirmation of the project's specific all-fluid Rolls-Royce rule.
- [The Ignition of Flammable Fluids by Hot Surfaces](https://store.astm.org/stp44657s.html),
  Rolls-Royce Limited research, ASTM (1966): reports effects of air velocity
  and test configuration on measured ignition temperatures. This supports
  distinguishing an engineering screen from a physical ignition threshold.
