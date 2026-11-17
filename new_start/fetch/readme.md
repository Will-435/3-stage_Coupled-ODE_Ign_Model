# Fetch: velocity and air-temperature inputs

`fetch.py` accepts **inlet air velocity in m/s** and **air temperature in °C**. It checks each against the measured range and prints every distinct observed combination of nominal settings, with both entered values repeated alongside each combination. No hot-surface threshold, interpolation or probability is calculated yet.

## Run

From this directory:

```sh
python fetch.py
```

Enter the two values when prompted, or provide them directly:

```sh
python fetch.py 2.5 120
```

Here `120` means **120°C**, not 120°F. Supplying only velocity prompts for temperature. The environment needs pandas and openpyxl, as in the existing analyses.

## Validation

Both endpoints are accepted. Current measured ranges are:

- Velocity: **0 to 7.982712 m/s** (0 to 26.19 ft/s).
- Air temperature: **20 to 355°C** (68 to 671°F).

Out-of-range, non-numeric and non-finite inputs print the corresponding message and stop:

```text
Not a valid input. Please choose a number between 0 and 7.982712 m/s
Not a valid input. Please choose a number between 20 and 355 °C
```

Ranges are read from measured columns in `../high realism/data/input/App_A.xlsx`, which contains the complete Appendix A transcription for both experimental phases. The workbook is not modified. It has no separate measurement of liquid inlet velocity. Overall bounds do not imply every value was tested or that the same ranges apply to each individual configuration.

## Printed combinations

The table includes both user inputs, apparatus, fuel, release method, spray direction, location, duct configuration/heating, impingement, special conditions, nominal velocity, nominal air temperature, nominal pressure, nominal injection flow and nominal duration. Units appear in column names. Nominal reconstruction reuses the existing `nominal_settings.py`; high-realism candidates remain provisional and conflicting headings are labelled. Unavailable values remain marked, rather than invented. Fluid temperature and absolute nominal surface temperature are unavailable and are not offered as inputs.

Each row represents a distinct setting combination present in the workbook after existing nominal reconstruction; duplicate trial combinations are removed. This is **not** a Cartesian product of all possible settings. It is also **not yet a list of matches to the entered velocity and air temperature**: the entered values are printed alongside all recorded combinations, ready for the next filtering step. No nearest-neighbour or interpolation rule has been added. Missing high-realism injection settings remain missing rather than being filled with general protocol defaults.
