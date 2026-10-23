JP-4 ignition probability baseline

I made a simple logistic regression model using the Fire/No Fire results in Appendix A of the INSANEDOC report. For now I used the JP-4 stream tests at location 5 in the high-realism setup. There are 78 injections from six test series: 27 fires and 51 no fires.

The three conditions I'm looking at are air pressure, air velocity and air temperature. The model also needs the measured duct/hot-surface temperature to predict the chance of ignition for a particular injection.

To run it, open a terminal in this folder and use:

```bash
python -m pip install -r requirements.txt
python train.py
python predict.py --pressure 99 --velocity 0.61 --air-temp 50 --surface-temp 660
```

Pressure is in absolute kPa, velocity in m/s, and both temperatures in °C. The example gives about 45.5%. train.py reads selected_trials.csv and saves the fitted model as model.joblib. predict.py loads that model to make a prediction.

I checked it by leaving out one whole test series at a time, training on the other five, then predicting the held-out tests. The Brier score was 0.145, compared with 0.194 for a simpler model using only hot-surface temperature. Lower is better. We can compare this baseline with the GAM using the same tests and the same splits.

This is still a first model. Fluid temperature wasn't recorded for each injection, so I couldn't include it or check that it was exactly constant. The extracted rows were cross-checked, but I haven't checked every one against the PDF by hand, and some test settings may differ between series. The output is a probability for a given surface temperature, not MHSIT.
