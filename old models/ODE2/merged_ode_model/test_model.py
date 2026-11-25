import json
import unittest
from pathlib import Path
from dataclasses import replace
import numpy as np
from model import Parameters, solve, ignition_delay_s, boundary_temperature_K

P = Parameters(**json.loads((Path(__file__).parent/'demo_config.json').read_text())['parameters'])

class ModelTests(unittest.TestCase):
    def test_exact_thermal_solution(self):
        r=solve(P,900,320,.6,99000)
        a,b=P.rates(.6)
        eq=(a*900+b*320)/(a+b)
        expected=eq+(320-eq)*np.exp(-(a+b)*r['time_s'])
        np.testing.assert_allclose(r['temperature_K'],expected,atol=2e-5)

    def test_constant_temperature_clock_and_event(self):
        tau=ignition_delay_s(1000,99000,P)
        r=solve(P,1000,1000,.1,99000)
        self.assertTrue(r['ignited'])
        self.assertAlmostEqual(r['ignition_time_s'],tau,places=7)
        np.testing.assert_allclose(r['induction'],r['time_s']/tau,atol=1e-8)

    def test_zero_speed_and_cooling(self):
        self.assertEqual(P.rates(0)[1],0)
        self.assertAlmostEqual(P.residence_time(0),P.effective_length_m/P.local_speed_floor_m_s)
        r=solve(P,700,320,0,99000)
        self.assertLessEqual(r['time_s'][-1],r['residence_time_s'])

    def test_no_cooling_reduces_to_old_thermal_form(self):
        q=replace(P,h_air_ref_W_m2_K=0)
        r=solve(q,800,320,.5,99000)
        a,_=q.rates(.5)
        np.testing.assert_allclose(r['temperature_K'],800+(320-800)*np.exp(-a*r['time_s']),atol=2e-5)

    def test_boundary(self):
        b=boundary_temperature_K(P,322,.61,99000)
        self.assertEqual(b['status'],'bracketed')
        r=solve(P,b['temperature_K'],322,.61,99000)
        self.assertAlmostEqual(r['progress_at_stop'],1,places=4)
        self.assertIsNone(boundary_temperature_K(P,322,.61,99000,300,400)['temperature_K'])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError): solve(P,900,320,-1,99000)
        with self.assertRaises(ValueError): replace(P,local_speed_floor_m_s=0)

if __name__=='__main__': unittest.main()
