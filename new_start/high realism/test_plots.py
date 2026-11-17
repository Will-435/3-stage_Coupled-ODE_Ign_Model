"""Checks of apparatus separation, grouping integrity and explicit figure coverage."""
from pathlib import Path
import ast
import hashlib
import importlib.util
import json
import sys
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'data/plot_corr_cov_files'))
from plot_common import INPUT_WORKBOOK, DATA, clean_trials, prepare_panels, check_layout, CONTEXT, prepare_temperature_bubbles


class HighRealismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_excel(INPUT_WORKBOOK)
        cls.data, cls.rejected = clean_trials(cls.raw)
        cls.inventory = json.loads((DATA/'output/json/figure_functions.json').read_text())

    def test_original_workbook_unchanged_and_phases_disjoint(self):
        other = ROOT.parent/'simple duct/data/input/App_A.xlsx'
        self.assertEqual(hashlib.sha256(INPUT_WORKBOOK.read_bytes()).digest(), hashlib.sha256(other.read_bytes()).digest())
        self.assertEqual(len(self.raw),1861)
        self.assertEqual(len(self.data),1612)
        self.assertTrue(self.data.test_article.eq('high realism').all())
        self.assertTrue(self.rejected.empty)
        original = self.raw.set_index('row_id')
        actual = self.data.set_index('row_id')
        cols = ['duct_temp_f','vent_air_velocity_ftps','vent_air_temp_f','vent_air_press_psia','flow_rate_ml_s','injection_time_s']
        pd.testing.assert_frame_equal(actual[cols], original.loc[actual.index,cols])

    def test_provisional_settings_never_claim_verified(self):
        self.assertFalse(self.data.nominal_group_eligible.any())
        self.assertEqual(int(self.data.candidate_group_eligible.sum()),1389)
        self.assertEqual(int((~self.data.candidate_group_eligible).sum()),223)
        conflict = self.data.nominal_velocity_status.str.contains('conflict')
        self.assertFalse(self.data.loc[conflict,'candidate_group_eligible'].any())
        sweep = self.data.special_condition.fillna('').str.contains('no bleed air flow')
        self.assertFalse(self.data.loc[sweep,'candidate_group_eligible'].any())
        self.assertTrue(self.data.grouping_status.str.startswith('PROVISIONAL').all())

    def test_all_rows_accounted_for_once_in_direction_selections(self):
        ids=[]
        for fuel in ['5606','7808','83282','JP-4','JP-8']:
            for method in ['spray','stream','drip']:
                prefix=DATA/'output'/f'fuel_{fuel}'/f'release_method_{method}'
                for direction in ['upstream','downstream','not_applicable']:
                    folder=prefix/f'spray_direction_{direction}'
                    saved=pd.read_csv(DATA/'output/csv'/folder.relative_to(DATA/'output')/'filtered_trials.csv')
                    ids.extend(saved.row_id.tolist())
                    if saved.empty:
                        self.assertIn('no matching data', (folder/'readme.md').read_text())
                    else:
                        self.assertTrue(saved.fuel.astype(str).eq(fuel).all())
                        self.assertTrue(saved.release_method.eq(method).all())
                        self.assertTrue(saved.direction_group.eq(direction).all())
                combined=pd.read_csv(DATA/'output/csv'/prefix.relative_to(DATA/'output')/'combined/filtered_trials.csv')
                expected=self.data.loc[self.data.fuel.eq(fuel)&self.data.release_method.eq(method)]
                self.assertEqual(sorted(combined.row_id.tolist()),sorted(expected.row_id.tolist()))
        self.assertEqual(sorted(ids), sorted(self.data.row_id.tolist()))
        self.assertEqual(len(ids),len(set(ids)))

    def test_minima_keep_directions_and_held_conditions_separate(self):
        for fuel, group in self.data.groupby('fuel'):
            for method, trials in group.groupby('release_method'):
                panels=prepare_panels(trials,combined=True)
                seen=[]
                for panel in panels:
                    for line in panel['lines']:
                        part=line['trials']; seen.extend(part.row_id.tolist())
                        self.assertEqual(part.direction_group.nunique(),1)
                        self.assertEqual(part.nominal_air_temp_f.nunique(),1)
                        self.assertEqual(part.nominal_pressure_psia.nunique(),1)
                        for col in CONTEXT[1:]:
                            self.assertEqual(part[col].nunique(dropna=False),1)
                        fire=part.loc[part.fire_ignite.eq('F')]
                        expected=fire.groupby('nominal_velocity_ftps').duct_temp_f.min().sort_index()
                        actual=line['minima'].set_index('nominal_velocity_ftps').duct_temp_f.sort_index()
                        pd.testing.assert_series_equal(actual,expected)
                        self.assertFalse(line['fires'].row_id.isin(line['minima'].row_id).any())
                self.assertEqual(sorted(seen),sorted(trials.loc[trials.candidate_group_eligible,'row_id'].tolist()))

    def test_combined_and_separate_minima_are_identical(self):
        part=self.data.loc[self.data.fuel.eq('5606')&self.data.release_method.eq('spray')]
        combined=prepare_panels(part,combined=True)
        shared=[];separate=[]
        for panel in combined:
            for line in panel['lines']:
                shared.extend(line['minima'].row_id.tolist())
        for _,direction in part.groupby('direction_group'):
            for panel in prepare_panels(direction):
                for line in panel['lines']:
                    separate.extend(line['minima'].row_id.tolist())
        self.assertEqual(sorted(shared),sorted(separate))

    def test_empty_panels_omitted_but_nonignition_observations_kept(self):
        self.assertEqual(prepare_panels(self.data.iloc[:0]), [])
        selection=self.data.loc[self.data.fuel.eq('JP-4') & self.data.release_method.eq('spray')]
        panels=prepare_panels(selection, combined=True)
        self.assertTrue(panels)
        self.assertTrue(all(panel['row_ids'] for panel in panels))
        self.assertTrue(all(panel['lines'] for panel in panels))
        no_fire=self.data.loc[self.data.candidate_group_eligible & self.data.fire_ignite.eq('N')].iloc[:1]
        panels=prepare_panels(no_fire)
        self.assertEqual(len(panels),1)
        self.assertEqual(len(panels[0]['lines'][0]['no_fires']),1)
        self.assertTrue(panels[0]['lines'][0]['minima'].empty)

    def test_temperature_bubbles_preserve_exact_counts_and_separate_contexts(self):
        self.assertEqual(prepare_temperature_bubbles(self.data.iloc[:0]), [])
        for _, selection in self.data.groupby(['fuel','release_method']):
            ids=[]
            for figure in prepare_temperature_bubbles(selection):
                for panel in figure['panels']:
                    self.assertEqual(len(panel['lines']),1)
                    trials=panel['lines'][0]['trials']
                    self.assertTrue(trials.nominal_air_temp_f.eq(figure['temperature_f']).all())
                    self.assertEqual(trials.direction_group.nunique(),1)
                    bubbles=panel['bubbles']
                    self.assertEqual(int(bubbles.n_trials.sum()),len(trials))
                    self.assertEqual(int(bubbles.n_fire.sum()),int(trials.fire_ignite.eq('F').sum()))
                    self.assertEqual(int(bubbles.n_no_fire.sum()),int(trials.fire_ignite.eq('N').sum()))
                    for _, bubble in bubbles.iterrows():
                        ids.extend(bubble.row_ids)
                        rows=trials.set_index('row_id').loc[bubble.row_ids]
                        self.assertTrue(rows.surface_temp_c.eq(bubble.surface_temp_c).all())
                        self.assertTrue(rows.nominal_velocity_m_s.eq(bubble.nominal_velocity_m_s).all())
            expected=selection.loc[selection.candidate_group_eligible,'row_id'].tolist()
            self.assertEqual(sorted(ids),sorted(expected))

    def test_one_temperature_bubble_artists_and_trial_count_sizes(self):
        import matplotlib.pyplot as plt
        path=DATA/'plot_corr_cov_files/fuel_JP-4/release_method_spray/combined.py'
        spec=importlib.util.spec_from_file_location('bubble_combined',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        prepared=next(f for f in module.bubble_figures if f['temperature_f']==120.)
        with patch('matplotlib.figure.Figure.savefig') as save,patch('matplotlib.pyplot.close'):
            module.plot_JP_4_spray_combined_bubble_120F()
            figure=plt.gcf()
            self.assertEqual(len(figure.axes),len(prepared['panels']))
            for ax,panel in zip(figure.axes,prepared['panels']):
                self.assertEqual(len(ax.collections),3)
                np.testing.assert_allclose(ax.collections[0].get_sizes(),65*panel['fire_bubbles'].n_fire)
                np.testing.assert_allclose(ax.collections[1].get_sizes(),65*panel['no_fire_bubbles'].n_no_fire)
                np.testing.assert_allclose(ax.collections[2].get_sizes(),65*panel['minimum_bubbles'].n_fire)
                self.assertEqual(len(ax.collections[2].get_facecolors()),0)
                np.testing.assert_allclose(ax.lines[0].get_xdata(),panel['lines'][0]['minima'].surface_temp_c)
        save.assert_called_once();plt.close(figure)

    def test_layout_changes_raise_instead_of_omitting_groups(self):
        panels=prepare_panels(self.data.loc[self.data.fuel.eq('JP-4')&self.data.release_method.eq('spray')])
        with self.assertRaisesRegex(ValueError,'groups changed'):
            check_layout(panels,[])

    def test_one_explicit_function_for_every_generated_png(self):
        forbidden=(ast.For,ast.AsyncFor,ast.While,ast.ListComp,ast.SetComp,ast.DictComp,ast.GeneratorExp)
        expected={i['output'] for i in self.inventory}
        actual={str(p.relative_to(ROOT)) for p in (DATA/'output').rglob('*.png')}
        self.assertEqual(actual,expected)
        self.assertEqual(len({i['function'] for i in self.inventory}),len(self.inventory))
        for item in self.inventory:
            tree=ast.parse((ROOT/item['file']).read_text())
            function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==item['function'])
            self.assertFalse(any(isinstance(n,forbidden) for n in ast.walk(function)))
            self.assertEqual(sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='savefig' for n in ast.walk(function)),1)
            self.assertIn('pd.read_excel', (ROOT/item['file']).read_text().split('# %% GRAPH:')[0])
        runner=ast.parse((ROOT/'run_all.py').read_text())
        self.assertFalse(any(isinstance(n,forbidden) for n in ast.walk(runner)))
        for source in (DATA/'plot_corr_cov_files').rglob('*.py'):
            tree=ast.parse(source.read_text())
            for node in tree.body:
                if isinstance(node,ast.FunctionDef) and node.name=='main':
                    self.assertFalse(any(isinstance(n,forbidden) for n in ast.walk(node)))

    def test_json_is_centralised_and_pooled_matrices_are_phase_specific(self):
        folder=DATA/'output/json'
        self.assertTrue(all(p.is_relative_to(folder) for p in ROOT.rglob('*.json')))
        self.assertTrue(all(p.is_relative_to(DATA/'output/csv') for p in (DATA/'output').rglob('*.csv')))
        for manifest in folder.rglob('generated_files.json'):
            picture_folder=DATA/'output'/manifest.parent.relative_to(folder)
            for name in json.loads(manifest.read_text()):
                parent=(manifest.parent if Path(name).suffix=='.json' else
                        DATA/'output/csv'/picture_folder.relative_to(DATA/'output') if Path(name).suffix=='.csv' else picture_folder)
                self.assertTrue((parent/name).is_file(),str(parent/name))
        for fuel, data in self.data.groupby('fuel'):
            saved=json.loads((folder/f'fuel_{fuel}/pooled_matrices/matrices.json').read_text())
            self.assertEqual(sorted(saved['row_ids']),sorted(data.row_id.tolist()))
            cols=saved['columns']
            np.testing.assert_allclose(pd.DataFrame(saved['correlation']).loc[cols,cols],data[cols].corr(),atol=1e-9)
            np.testing.assert_allclose(pd.DataFrame(saved['sample_covariance']).loc[cols,cols],data[cols].cov(),atol=1e-9,rtol=1e-9)

    def test_only_temperature_named_bubble_pngs_are_retained(self):
        self.assertTrue(self.inventory)
        self.assertTrue(all(Path(item['output']).name.startswith('bubble_air_temperature_') for item in self.inventory))
        self.assertEqual(len(self.inventory), 67)


if __name__=='__main__':
    unittest.main()
