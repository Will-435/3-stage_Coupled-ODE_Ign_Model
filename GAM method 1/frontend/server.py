"""
Back end for the GAMM front end: serves the page and answers POST /api/predict with thresholds, the ignition
probability at the engineer's surface temperature, the support label and the refusal status.

All the maths is the tested mhsit code (thresholds.py, support.py). This file only turns a JSON request into a
query table and the result back into JSON, so a MATLAB back end could replace it by answering the same API.

Run from this folder:  python server.py   then open http://127.0.0.1:8765
Needs numpy, pandas, scipy and statsmodels, and frontend_model.pkl from export_model.py.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse
import json
import math
import pickle
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PACKAGE_FOLDER = HERE.parent / "mhsit_gamm"
sys.path.insert(0, str(PACKAGE_FOLDER))

from mhsit.io import fahrenheit_to_celsius  # noqa: E402
from mhsit.support import assign_status, support_scores  # noqa: E402
from mhsit.thresholds import ignition_probability, quantile_label, threshold_table  # noqa: E402


MODEL_FILE = HERE.parent / "data" / "output" / "numerical" / "mhsit_gamm" / "model" / "frontend_model.pkl"
DEFAULT_PORT = 8765
HOST = "127.0.0.1"
STATIC_FILES = {"/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"),
                "/style.css": ("style.css", "text/css"), "/app.js": ("app.js", "text/javascript")}
CURVE_QUANTILES = [0.5, 0.1, 0.01]
CURVE_VELOCITY_MAX_FTS = 15.0
CURVE_POINTS = 31
WIDTH_COLUMN = "T50_width_F"
MEDIAN_LABEL = quantile_label(0.5)
# Accepted input ranges. Wider than the tested ranges on purpose: the support label, not the form, says
# whether a query is supported.
INPUT_LIMITS = {"vel_fts": (0.0, 40.0), "air_press_psia": (0.5, 40.0), "air_temp_F": (-60.0, 900.0),
                "surface_temp_F": (0.0, 2000.0), "fluid_temp_F": (-60.0, 400.0)}
FLUID_LABELS = {"5606": "MIL-H-5606 hydraulic fluid", "83282": "MIL-H-83282 hydraulic fluid",
                "7808": "MIL-L-7808 engine oil", "JP-4": "JP-4 fuel", "JP-8": "JP-8 fuel"}


def load_model(path: Path) -> dict:
    """
    Reads the exported model and rebuilds the tested-runs table.

    INPUTS:
        * path: frontend_model.pkl

    OUTPUTS:
        * dict with fits, weights, runs (DataFrame), config and meta
    """
    if not path.exists():
        raise SystemExit(f"{path} not found. Run export_model.py first (see README.md).")
    with open(path, "rb") as handle:
        model = pickle.load(handle)
    model["runs"] = pd.DataFrame(model["runs"])
    return model


def clean_number(value) -> float | None:
    """
    A float for JSON, or None for nan and infinity.

    INPUTS:
        * value: number

    OUTPUTS:
        * float or None
    """
    value = float(value)
    return value if math.isfinite(value) else None


def parse_query(body: dict, design) -> dict:
    """
    Checks the request fields and returns one query row.

    INPUTS:
        * body: decoded JSON request
        * design: the fit's Design, for the known category levels

    OUTPUTS:
        * dict with fluid, mode, article and the numeric conditions
    """
    query = {}
    for name, levels in [("fluid", design.fluids), ("mode", design.modes), ("article", design.articles)]:
        if body.get(name) not in levels:
            raise ValueError(f"{name} must be one of {levels}")
        query[name] = body[name]
    for name, (lower, upper) in INPUT_LIMITS.items():
        try:
            value = float(body[name])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"{name} must be a number")
        if not lower <= value <= upper:
            raise ValueError(f"{name} must be between {lower:g} and {upper:g}")
        query[name] = value
    return query


def threshold_rows(model: dict, queries: pd.DataFrame, quantiles: list) -> pd.DataFrame:
    """
    Marginal thresholds for each query and q, with the support label and refusal status of each row.

    INPUTS:
        * model: loaded export
        * queries: query rows
        * quantiles: q values

    OUTPUTS:
        * long DataFrame, one row per query and q
    """
    queries = queries.reset_index(drop = True).assign(query_index = lambda frame: frame.index)
    table = threshold_table(model["fits"], model["weights"], queries, quantiles, "marginal")
    table = pd.concat([table, support_scores(table, model["runs"], model["config"]["support_scales"])], axis = 1)
    widths = table.loc[table["quantity"] == MEDIAN_LABEL].set_index("query_index")["T_width_F"]
    table[WIDTH_COLUMN] = table["query_index"].map(widths)
    return assign_status(table, model["config"], WIDTH_COLUMN, ["T_lb95_F"], ["T_med_F", "T_lb95_F"])


def predict(model: dict, body: dict) -> dict:
    """
    Everything the page shows for one set of engineer inputs.

    INPUTS:
        * model: loaded export
        * body: decoded JSON request

    OUTPUTS:
        * JSON-ready dict
    """
    fit = next(iter(model["fits"].values()))
    query = parse_query(body, fit.design)
    query_frame = pd.DataFrame([query])

    rows = threshold_rows(model, query_frame, model["config"]["quantiles"])
    thresholds = [{"label": row.quantity, "q": row.q, "med_F": clean_number(row.T_med_F), "lb95_F": clean_number(row.T_lb95_F),
                   "ub95_F": clean_number(row.T_ub95_F), "med_C": clean_number(row.T_med_C), "lb95_C": clean_number(row.T_lb95_C),
                   "status": row.status, "message": row.status_message} for row in rows.itertuples()]
    probability = ignition_probability(model["fits"], model["weights"], query_frame, "surface_temp_F").iloc[0]
    first = rows.iloc[0]

    grid = np.linspace(0.0, CURVE_VELOCITY_MAX_FTS, CURVE_POINTS)
    curve_frame = pd.DataFrame([{**query, "vel_fts": velocity} for velocity in grid])
    curve_rows = threshold_rows(model, curve_frame, CURVE_QUANTILES)
    curve = {"vel_fts": grid.tolist(), "support": curve_rows.loc[curve_rows["q"] == CURVE_QUANTILES[0], "support_label"].tolist()}
    for probability_level in CURVE_QUANTILES:
        block = curve_rows.loc[curve_rows["q"] == probability_level]
        label = quantile_label(probability_level)
        curve[f"{label}_med_F"] = [clean_number(value) for value in block["T_med_F"]]
        curve[f"{label}_lb95_F"] = [clean_number(value) for value in block["T_lb95_F"]]

    lower_bounds = [row["lb95_F"] for row in thresholds if row["lb95_F"] is not None]
    return {"query": query, "support_label": first.support_label, "support_nearest_dist": clean_number(first.support_nearest_dist),
            "support_runs_within_1": int(first.support_runs_within_1),
            "refused": bool((rows["status"] == "refused").any()),
            "messages": sorted({message for message in rows["status_message"] if message}),
            "p_ign_med": clean_number(probability["p_ign_med"]), "p_ign_ub95": clean_number(probability["p_ign_ub95"]),
            "surface_temp_C": clean_number(fahrenheit_to_celsius(query["surface_temp_F"])),
            "thresholds": thresholds, "curve": curve,
            "lowest_lower_bound_F": min(lower_bounds) if lower_bounds else None}


def describe(model: dict) -> dict:
    """
    Static facts the page needs: category levels, defaults, data source and model.

    INPUTS:
        * model: loaded export

    OUTPUTS:
        * JSON-ready dict
    """
    fit = next(iter(model["fits"].values()))
    point = model["config"]["operating_point"]
    defaults = {"fluid": point["fluid"], "mode": point["mode"], "article": fit.design.articles[0], "vel_fts": point["V_fts"],
                "air_press_psia": point["P_psia"], "air_temp_F": point["Ta_F"], "surface_temp_F": point["Ts_F"],
                "fluid_temp_F": 80.0}
    tested = model["runs"].groupby(["fluid", "mode"]).size()
    return {"fluids": [{"value": fluid, "label": FLUID_LABELS.get(fluid, fluid)} for fluid in fit.design.fluids],
            "modes": fit.design.modes, "articles": fit.design.articles, "defaults": defaults,
            "tested_combinations": [{"fluid": fluid, "mode": mode, "runs": int(count)} for (fluid, mode), count in tested.items()],
            "meta": model["meta"], "weights": {link: clean_number(weight) for link, weight in model["weights"].items()},
            "support_scales": model["config"]["support_scales"], "refusal_width_F": model["config"]["refusal_width_F"]}


def make_handler(model: dict):
    """
    Request handler class bound to the loaded model.

    INPUTS:
        * model: loaded export

    OUTPUTS:
        * BaseHTTPRequestHandler subclass
    """
    class Handler(BaseHTTPRequestHandler):
        """
        Serves the three static files and the two API routes.
        """

        def send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/api/meta":
                self.send_json(200, describe(model))
                return
            if self.path not in STATIC_FILES:
                self.send_error(404)
                return
            name, content_type = STATIC_FILES[self.path]
            body = (HERE / name).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            if self.path != "/api/predict":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                self.send_json(200, predict(model, json.loads(self.rfile.read(length) or b"{}")))
            except (ValueError, KeyError) as error:
                self.send_json(400, {"error": str(error)})

        def log_message(self, format: str, *args) -> None:
            sys.stderr.write(f"{self.address_string()} {format % args}\n")

    return Handler


def main() -> None:
    """
    Command line entry point.
    """
    parser = argparse.ArgumentParser(description = "Serve the GAMM front end.")
    parser.add_argument("--port", type = int, default = DEFAULT_PORT)
    parser.add_argument("--model-file", type = Path, default = MODEL_FILE)
    arguments = parser.parse_args()
    model = load_model(arguments.model_file)
    server = ThreadingHTTPServer((HOST, arguments.port), make_handler(model))
    print(f"GAMM front end on http://{HOST}:{arguments.port}  ({model['meta']['model']}, data {model['meta']['input_csv']})", flush = True)
    server.serve_forever()


if __name__ == "__main__":
    main()
