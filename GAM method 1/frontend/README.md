# GAMM front end

A web page where an engineer enters an operating point (fluid, leak type, test article, air velocity, pressure, air
temperature, fluid temperature and surface temperature) and gets:

- the chance of ignition at that surface temperature, with a 95% upper bound
- the thresholds T50, T10, T01 and T001, each with a 95% lower bound (the safety number)
- whether the query is well supported, weakly supported or an extrapolation, and any refusal reason
- a chart of T50, T10 and the T01 lower bound against air velocity, with the operating point

The page (`index.html`, `style.css`, `app.js`) does no maths. It sends the inputs to the back end (`server.py`),
which calls the tested `mhsit` code in `../mhsit_gamm`. A MATLAB back end can replace `server.py` by answering the
same two requests (see API below).

## Run it

From this folder, with numpy, pandas, scipy and statsmodels installed:

```bash
python server.py
```

Then open http://localhost:8765. Use `--port` to change the port.

## Which fit it shows

`server.py` reads `../data/output/numerical/mhsit_gamm/model/frontend_model.pkl`, a 1 MB copy of the fit with
2,000 posterior draws per link. Make it after a full `mhsit.run_all`, in the environment of
`../mhsit_gamm/requirements.txt`:

```bash
python export_model.py --config ../mhsit_gamm/config.yaml --model gamm
```

The current file comes from the **synthetic** data, so its numbers are a demonstration only, and the page says so.
After the real-data run (board issue #12), export from that run's config to show real thresholds.

## API

- `GET /api/meta`: category levels, default inputs, data source, model and link weights.
- `POST /api/predict` with JSON `{fluid, mode, article, vel_fts, air_press_psia, air_temp_F, fluid_temp_F, surface_temp_F}`.
  It returns `support_label`, `refused`, `messages`, `p_ign_med`, `p_ign_ub95`, a list of `thresholds` (label, q,
  median and 95% bounds in F and C, status), and `curve` (thresholds on a 0 to 15 ft/s velocity grid with the
  support label at each point). Bad inputs return status 400 with `{error}`.
