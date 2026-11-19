# Merged heating and ignition-induction model

This implements the group's current two-equation model: surface heating, air cooling with a velocity power law, and an induction clock. It does not include reaction self-heating, evaporation, fuel depletion or a probability calibration.

## Run

Install Python 3.10 or newer, then open this folder in VS Code or a terminal:

```
pip install -r requirements.txt
python predict.py
```

The default configuration is located relative to the script, so the VS Code Run button also works. Results appear in `results`: a JSON prediction, a CSV trajectory and a PNG plot.

```
python predict.py --surface-C 650 --air-C 49 --velocity 0.61 --pressure-kPa 99
python test_model.py
```

Edit `demo_config.json` to change the model coefficients. Temperature inputs in the command line are Celsius; pressure is absolute kPa. Internally temperature is Kelvin, pressure is Pa and time is seconds. The Python API `solve` uses SI units. `boundary_temperature_K` returns a bracketed deterministic threshold or a status explaining that the supplied search interval did not bracket it.

## Parameters and assumptions

All thermal, geometric and residence parameters in the supplied configuration are illustrative. This is a new implementation of the agreed equations, not an update of a supplied team source file and not a newly trained model. No experimental dataset is used for this demonstration. Changing the thermal equation invalidates reuse of the previous model's fitted probability coefficients without refitting.

The cooling law follows the final equation in the supplied handwritten derivation: h_air = h_air_ref (v/v_ref)^n. Do not multiply the cooling term by velocity again. An extra dimensional velocity would make the heat-rate units inconsistent with h in W/(m² K). n=0.5 is an assumed flow-regime scaling, not a universal result for laminar flow or all duct geometries. Its use requires checking geometry, Reynolds number and the relevant correlation. At zero imposed speed this chosen law gives zero forced cooling; natural convection is omitted. The speed floor only regularizes residence time and is not inserted into this heat-transfer law.

The induction closure retains the previous prototype's provisional parameters: prefactor 1.68e-11 s, activation energy 37.8 kcal/mol = 158155.2 J/mol, and pressure exponent 2, with pressure normalized by 101325 Pa. These are legacy correlation inputs, not values established by the new handwritten heat-transfer derivation. Their applicability to JP-8 and the intended temperature/pressure range still needs checking against the original report and its underlying reference; do not describe this configuration as independently validated JP-8 kinetics.

Effective length and the positive local-speed floor are closure parameters, not demonstrated measured flow properties. Initial mixture temperature equals incoming air temperature by default. `solve(..., initial_K=...)` supports another initial temperature.

Both ODEs evolve simultaneously. Integration stops at I=1 or the residence limit, whichever occurs first. I=1 is an assumed deterministic induction criterion, not a 50% probability. No post-ignition burning trajectory is computed. The threshold is the lowest surface temperature meeting this criterion within the selected bracket; failure to find it does not establish safety beyond that bracket. It is a model boundary, not an independently validated engineering safety limit.

For dashboard use import `Parameters`, `solve` and `boundary_temperature_K` from `model.py`. Plot the returned time, temperature and induction arrays. Read `ignited`, `ignition_time_s` and `residence_time_s` for the result; there is no probability field.

`equations.md` and `equations.png` contain only the model equations and symbol definitions. The six tests check mathematical implementation, not experimental accuracy.
