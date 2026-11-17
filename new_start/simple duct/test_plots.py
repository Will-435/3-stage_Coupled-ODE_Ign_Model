"""Tests for report-guided nominal reconstruction and explicit curve plots."""
from pathlib import Path
import ast
import importlib.util
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "data/plot_corr_cov_files"))
from plot_common import (INPUT_WORKBOOK, clean_trials, build_panels, PRESSURE,
                         AIR_TEMP, SURFACE_TEMP, prepare_plot_data, require_layout,
                         evaluate_observed_minimum)
from plot_common import prepare_comparison_grid
from nominal_settings import nearest_setting


class NominalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_excel(INPUT_WORKBOOK, sheet_name="data")
        cls.data, cls.excluded = clean_trials(cls.raw)

    def test_measured_values_and_source_ids_are_preserved(self):
        self.assertEqual(len(self.raw), len(self.data)+len(self.excluded))
        measured = ["vent_air_velocity_ftps", "vent_air_temp_f", "vent_air_press_psia", "duct_temp_f"]
        pd.testing.assert_frame_equal(self.raw.set_index("row_id")[measured].loc[self.data.row_id],
                                      self.data.set_index("row_id")[measured])
        self.assertTrue(self.data.row_id.is_unique)

    def test_report_simple_duct_targets_and_injection_conditions(self):
        d = self.data.loc[self.data.test_article == "simple duct"]
        self.assertEqual(len(d), 249)
        self.assertTrue(d.nominal_group_eligible.all())
        self.assertTrue(d.nominal_velocity_ftps.isin([1,2,4,6,8]).all())
        self.assertTrue(d.nominal_air_temp_f.eq(120).all())
        self.assertTrue(d.nominal_pressure_psia.eq(14.4).all())
        self.assertTrue(d.nominal_flow_rate_ml_s.eq(8).all())
        self.assertTrue(d.nominal_injection_time_s.eq(5).all())

    def test_previously_merged_airflows_are_separate(self):
        d = self.data.set_index("row_id")
        self.assertEqual(d.loc[52,"nominal_velocity_ftps"], 1)
        self.assertEqual(d.loc[60,"nominal_velocity_ftps"], 1)
        self.assertEqual(d.loc[53,"nominal_velocity_ftps"], 2)
        self.assertEqual(d.loc[62,"nominal_velocity_ftps"], 2)

    def test_ties_and_distant_measurements_not_forced(self):
        nominal, candidate, status = nearest_setting(pd.Series([1.15,2.07,1.5,3.,26.19]), [1,2,4,6,8], .5)
        self.assertEqual(nominal.iloc[0],1)
        self.assertEqual(nominal.iloc[1],2)
        self.assertTrue(nominal.iloc[2:].isna().all())
        self.assertIn("ambiguous",status.iloc[2])
        self.assertIn("outside",status.iloc[4])

    def test_unknown_settings_and_high_realism_not_falsely_verified(self):
        self.assertTrue(self.data.nominal_surface_temp_f.isna().all())
        self.assertTrue(self.data.nominal_fluid_temp_f.isna().all())
        high = self.data.loc[self.data.test_article == "high realism"]
        self.assertFalse(high.nominal_group_eligible.any())
        explicit = high.special_condition.fillna("").str.contains("20 fps")
        self.assertTrue(high.loc[explicit,"nominal_velocity_ftps"].eq(20).all())
        self.assertTrue(high.loc[explicit,"nominal_velocity_status"].str.contains("conflict").all())
        sweep = high.special_condition.fillna("").str.contains("no bleed air flow")
        self.assertTrue(high.loc[sweep,"nominal_air_temp_f"].isna().all())

    def test_group_minima_and_piecewise_curves(self):
        d = self.data.loc[(self.data.fuel=="5606") & (self.data.duct_config=="bare")]
        for varied in [PRESSURE,AIR_TEMP]:
            panels, boundaries, audit = build_panels(d,varied)
            self.assertEqual(len(panels),2)
            ids=[i for g in audit for i in g["trial_row_ids"]]
            self.assertEqual(sorted(ids),sorted(d.row_id.tolist()))
            source=d.set_index("row_id")
            for g in audit:
                trials=source.loc[g["trial_row_ids"]]
                self.assertEqual(trials.nominal_velocity_ftps.nunique(),1)
                self.assertEqual(trials.nominal_air_temp_f.nunique(),1)
                self.assertEqual(trials.nominal_pressure_psia.nunique(),1)
                fires=trials.loc[trials.fire_ignite=="F"]
                if fires.empty:
                    self.assertIsNone(g["boundary_row_id"])
                else:
                    self.assertEqual(source.loc[g["boundary_row_id"],SURFACE_TEMP],fires[SURFACE_TEMP].min())
            for panel in panels:
                for line in panel["lines"]:
                    points=line["points"]
                    if len(points)>=2:
                        x=[p["nominal_velocity_ftps"] for p in points]
                        y=[p["surface_temp_c"] for p in points]
                        np.testing.assert_allclose(evaluate_observed_minimum(points,x),y)
                        with self.assertRaisesRegex(ValueError,"Extrapolation"):
                            evaluate_observed_minimum(points,min(x)-1)

    def test_saved_annotations_and_selection(self):
        folder=ROOT/"data/output/json"
        full=json.loads((folder/"nominal_settings/annotated_trials.json").read_text())["trials"]
        self.assertEqual(len(full),len(self.data))
        self.assertTrue(all("nominal_assignment_status" in row for row in full))
        for fuel in ["5606","JP-4"]:
            for config,directory in [("bare","duct_config_bare"),("with clamp","duct_config_with_clamp"),("with clamp (vertical)","duct_config_with_clamp_vertical")]:
                saved=json.loads((folder/f"fuel_{fuel}"/directory/"filtered_trials.json").read_text())["trials"]
                expected=self.data.loc[(self.data.fuel==fuel)&(self.data.duct_config==config)]
                self.assertEqual({r["row_id"] for r in saved},set(expected.row_id))
                if expected.empty:
                    self.assertIn("no matching data",(ROOT/"data/output"/f"fuel_{fuel}"/directory/"readme.md").read_text())

    def test_pooled_matrices_remain_based_on_measured_variables(self):
        for fuel in ["5606","JP-4"]:
            saved=json.loads((ROOT/"data/output/json"/f"fuel_{fuel}"/"pooled_matrices/matrices.json").read_text())
            expected=self.data.loc[(self.data.fuel==fuel) & self.data.test_article.eq("simple duct")]
            cols=list(saved["columns"])
            np.testing.assert_allclose(pd.DataFrame(saved["correlation"]).loc[cols,cols],expected[cols].corr(),atol=1e-9)
            np.testing.assert_allclose(pd.DataFrame(saved["sample_covariance"]).loc[cols,cols],expected[cols].cov(),atol=1e-9,rtol=1e-9)

    def test_explicit_loop_free_function_for_each_figure(self):
        inventory=json.loads((ROOT/"data/output/json/figure_functions.json").read_text())
        self.assertEqual(len({i["function"] for i in inventory}),len(inventory))
        self.assertEqual({i["output"] for i in inventory},{str(p.relative_to(ROOT)) for p in (ROOT/"data/output").rglob("*.png")})
        forbidden=(ast.For,ast.AsyncFor,ast.While,ast.ListComp,ast.DictComp,ast.SetComp,ast.GeneratorExp)
        for item in inventory:
            tree=ast.parse((ROOT/item["file"]).read_text())
            function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==item["function"])
            self.assertFalse(any(isinstance(n,forbidden) for n in ast.walk(function)))
            self.assertEqual(sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=="savefig" for n in ast.walk(function)),1)
        self.assertFalse(any(isinstance(n,forbidden) for n in ast.walk(ast.parse((ROOT/"run_all.py").read_text()))))

    def test_all_json_centralised_and_manifests_valid(self):
        folder=ROOT/"data/output/json"
        self.assertTrue(all(p.is_relative_to(folder) for p in ROOT.rglob("*.json")))
        for manifest in folder.rglob("generated_files.json"):
            pictures=ROOT/"data/output"/manifest.parent.relative_to(folder)
            for name in json.loads(manifest.read_text()):
                self.assertTrue(((manifest.parent if Path(name).suffix==".json" else pictures)/name).is_file())

    def test_plot_artists_use_nominal_y_and_connect_all_minima(self):
        import matplotlib.pyplot as plt
        path=ROOT/"data/plot_corr_cov_files/fuel_5606/duct_type_bare.py"
        spec=importlib.util.spec_from_file_location("nominal_plot",path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch("matplotlib.figure.Figure.savefig") as save,patch("matplotlib.pyplot.close"):
            module.plot_5606_bare_air_temperature_01()
            figure=plt.gcf()
            total=0
            for ax in figure.axes:
                for line in ax.lines:
                    y=line.get_ydata()
                    total+=len(y)
                    if len(y):
                        self.assertEqual(line.get_marker(),"o")
                        self.assertEqual(line.get_markerfacecolor(),"none")
                        self.assertNotEqual(line.get_linestyle(),"None")
                        self.assertTrue(np.isin(np.round(np.asarray(y)/.3048,8),[1,2,4,6,8]).all())
            expected=sum(len(l["points"]) for p in module.air_temperature_panels for l in p["lines"])
            self.assertEqual(total,expected)
            self.assertTrue(figure.axes[0].get_shared_x_axes().joined(figure.axes[0],figure.axes[1]))
            self.assertTrue(figure.axes[0].get_shared_y_axes().joined(figure.axes[0],figure.axes[1]))
            self.assertEqual(figure.axes[0].get_xlim(),figure.axes[1].get_xlim())
            self.assertEqual(figure.axes[0].get_ylim(),figure.axes[1].get_ylim())
            np.testing.assert_allclose(figure.axes[0].get_yticks(),np.array([1,2,4,6,8])*.3048)
        save.assert_called_once()
        plt.close(figure)

    def test_preparation_precedes_plot_blocks_and_layout_guard(self):
        for path in (ROOT/"data/plot_corr_cov_files").glob("fuel_*/*.py"):
            tree=ast.parse(path.read_text())
            reads=[call for node in tree.body if not isinstance(node,ast.FunctionDef) for call in ast.walk(node)
                   if isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr=="read_excel"]
            self.assertEqual(len(reads),1)
            for function in [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name.startswith("plot_")]:
                self.assertLess(reads[0].lineno,function.lineno)
        with self.assertRaisesRegex(ValueError,"Data grouping changed"):
            require_layout([{"lines":[1,2]}],(1,))

    def test_pressure_columns_keep_all_nominal_velocities_and_heating_rows(self):
        import matplotlib.pyplot as plt
        current=self.data.loc[(self.data.fuel=="5606") & (self.data.duct_config=="bare")].copy()
        grid=prepare_comparison_grid(current,PRESSURE,plt.get_cmap("Blues"))
        self.assertEqual((grid["nrows"],grid["ncols"]),(2,1))
        self.assertEqual(grid["pressures_psia"],[14.4])
        self.assertEqual(grid["velocities_ftps"],[1,2,4,6,8])
        ids=[i for cell in grid["cells"].values() for i in cell["source_row_ids"]]
        self.assertEqual(sorted(ids),sorted(current.row_id.tolist()))
        # Counterfactual layout fixture only; never exported as experimental data.
        second=current.copy()
        second["row_id"]+=10000
        second["nominal_pressure_psia"]=10.
        combined=pd.concat([current,second],ignore_index=True)
        grid=prepare_comparison_grid(combined,PRESSURE,plt.get_cmap("Blues"))
        self.assertEqual((grid["nrows"],grid["ncols"]),(2,2))
        self.assertEqual(grid["pressures_psia"],[10.,14.4])
        self.assertEqual(set(grid["cells"]),{(0,0),(0,1),(1,0),(1,1)})
        self.assertEqual(sum(len(c["source_row_ids"]) for c in grid["cells"].values()),len(combined))


if __name__=="__main__":
    unittest.main()
