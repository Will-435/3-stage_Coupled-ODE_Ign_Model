"""Integration and model consistency checks; run python test_dashboard.py."""
import json
import subprocess
import sys
import time
import unittest
import urllib.request
import urllib.error
from pathlib import Path
import numpy as np
from engine import predict,log_progress,MODEL
ROOT=Path(__file__).resolve().parent

class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port=18743
        cls.proc=subprocess.Popen([sys.executable,str(ROOT/'server.py'),'--port',str(cls.port)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        cls.base=f'http://127.0.0.1:{cls.port}'
        for _ in range(100):
            try:urllib.request.urlopen(cls.base+'/api/meta',timeout=.2);break
            except Exception:time.sleep(.05)
        else:raise RuntimeError('Server did not start')
    @classmethod
    def tearDownClass(cls):cls.proc.terminate();cls.proc.wait(timeout=5)
    def post(self,body):
        req=urllib.request.Request(self.base+'/api/predict',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        return json.load(urllib.request.urlopen(req,timeout=20))
    def test_default_api(self):
        d=self.post({});self.assertEqual(len(d['curves']['ode']),251)
        self.assertTrue(0<=d['ode_probability']<=1)
        self.assertLessEqual(d['trajectory']['time_s'][-1],d['trajectory']['residence_time_s']+1e-10)
        self.assertTrue(np.isfinite(d['log_induction_at_exit']))
    def test_experimental_reference_scope(self):
        nominal = self.post({})['boundary_view']
        self.assertEqual(len(nominal['measured_velocity_m_s']), 7)
        self.assertAlmostEqual(nominal['interpolated_at_operating_point_C'], (1150-32)*5/9)
        self.assertEqual(nominal['fixed_screen_C'], 200)
        other = self.post({'pressure_kPa_abs': 95})['boundary_view']
        self.assertFalse(other['reference_conditions_match'])
        self.assertEqual(other['measured_velocity_m_s'], [])
        outside = self.post({'velocity_m_s': 4})['boundary_view']
        self.assertTrue(outside['reference_conditions_match'])
        self.assertIsNone(outside['interpolated_at_operating_point_C'])
    def test_thermal_exact_solution_and_clock(self):
        d=predict({'surface_C':400});t=d['trajectory'];o=MODEL['ode'];c=d['conditions']
        a=t['k1_s_inv'];b=t['k2_s_inv'];eq=(a*c['surface_C']+b*c['air_C'])/(a+b)
        exact=eq+(c['air_C']-eq)*np.exp(-(a+b)*np.array(t['time_s']))
        np.testing.assert_allclose(exact,t['temperature_C'],atol=1e-4)
        self.assertFalse(t['ignited'])
        self.assertAlmostEqual(np.log(t['progress_at_stop']),d['log_induction_at_exit'],places=5)
    def test_zero_air_speed(self):
        d=self.post({'velocity_m_s':0});self.assertEqual(d['trajectory']['k2_s_inv'],0)
        self.assertGreater(d['trajectory']['residence_time_s'],0)
    def test_ignition_and_boundary(self):
        d=predict({'surface_C':1000});self.assertTrue(d['trajectory']['ignited'])
        self.assertAlmostEqual(d['trajectory']['progress_at_stop'],1,places=6)
        bc=d['boundary']['temperature_C'];c=d['conditions']
        x=[c['pressure_kPa_abs']*1000,c['velocity_m_s'],c['air_C']+273.15,bc+273.15]
        self.assertAlmostEqual(float(log_progress(x)[0]),0,places=5)
        self.assertNotAlmostEqual(d['boundary']['temperature_C'],d['ode_p50']['temperature_C'],places=1)
    def test_bad_input(self):
        for body in [{'velocity_m_s':-1},{'pressure_kPa_abs':0},{'curve_min_C':800,'curve_max_C':550},[],{'air_C':True}]:
            with self.assertRaises(urllib.error.HTTPError) as ctx:self.post(body)
            self.assertEqual(ctx.exception.code,400)
    def test_static_resources(self):
        for path in ['/','/app.js','/style.css']:
            self.assertEqual(urllib.request.urlopen(self.base+path).status,200)
    def test_reproduces_saved_curves(self):
        import csv
        reference=ROOT/'data/reference_curves.csv'
        with reference.open() as f:rows=list(csv.DictReader(f))
        for v in [0,2,8]:
            d=predict({'velocity_m_s':v*.3048,'pressure_kPa_abs':14.4*6.894757293,'air_C':(120-32)*5/9,'curve_min_C':550,'curve_max_C':800})
            target=[r for r in rows if float(r['v_ft_s'])==v]
            np.testing.assert_allclose(d['curves']['ode'],[float(r['ode_probability']) for r in target],atol=1e-10)
            np.testing.assert_allclose(d['curves']['logistic'],[float(r['logistic_probability']) for r in target],atol=1e-10)
if __name__=='__main__':unittest.main()
