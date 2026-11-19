"""Finite-exposure heating/cooling and chemical-induction model; SI units."""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

@dataclass(frozen=True)
class Parameters:
    mass_kg: float
    cp_J_kg_K: float
    surface_area_m2: float
    air_area_m2: float
    h_surface_W_m2_K: float
    h_air_ref_W_m2_K: float
    velocity_ref_m_s: float
    velocity_exponent: float
    effective_length_m: float
    local_speed_floor_m_s: float
    tau_prefactor_s: float
    activation_energy_J_mol: float
    pressure_exponent: float
    pressure_ref_Pa: float

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not np.isfinite(value):
                raise ValueError(f'{name} must be finite')
            if name == 'pressure_exponent':
                continue
            if name in ('h_air_ref_W_m2_K', 'velocity_exponent'):
                if value < 0: raise ValueError(f'{name} must be nonnegative')
            elif value <= 0:
                raise ValueError(f'{name} must be positive')

    def rates(self, velocity):
        if not np.isfinite(velocity) or velocity < 0:
            raise ValueError('Air speed must be finite and nonnegative')
        capacity = self.mass_kg * self.cp_J_kg_K
        h_air = self.h_air_ref_W_m2_K * (velocity/self.velocity_ref_m_s)**self.velocity_exponent
        return (self.h_surface_W_m2_K*self.surface_area_m2/capacity,
                h_air*self.air_area_m2/capacity)

    def residence_time(self, velocity):
        self.rates(velocity)
        return self.effective_length_m / np.hypot(velocity, self.local_speed_floor_m_s)


def ignition_delay_s(temperature_K, pressure_Pa, params):
    if temperature_K <= 0 or pressure_Pa <= 0:
        raise ValueError('Absolute temperature and pressure must be positive')
    log_tau = (np.log(params.tau_prefactor_s)
               - params.pressure_exponent*np.log(pressure_Pa/params.pressure_ref_Pa)
               + params.activation_energy_J_mol/(8.314462618*temperature_K))
    return float(np.exp(np.clip(log_tau, -700, 700)))


def solve(params, surface_K, air_K, velocity_m_s, pressure_Pa, initial_K=None, samples=301):
    """Return pre-ignition trajectory. Stop at I=1 or residence-time limit."""
    initial_K = air_K if initial_K is None else initial_K
    for value in (surface_K, air_K, initial_K, pressure_Pa):
        if not np.isfinite(value) or value <= 0:
            raise ValueError('Temperatures (K) and absolute pressure (Pa) must be positive and finite')
    if samples < 2: raise ValueError('samples must be at least 2')
    k1, k2 = params.rates(velocity_m_s)
    t_res = params.residence_time(velocity_m_s)
    def rhs(t, y):
        temperature, progress = y
        return [k1*(surface_K-temperature)+k2*(air_K-temperature),
                1/ignition_delay_s(temperature, pressure_Pa, params)]
    def ignition(t, y): return y[1]-1
    ignition.terminal = True
    ignition.direction = 1
    solution = solve_ivp(rhs, (0, t_res), [initial_K, 0.0],
                         events=ignition, dense_output=True, method='DOP853',
                         rtol=1e-8, atol=[1e-7, 1e-10], max_step=t_res/40)
    if not solution.success: raise RuntimeError(solution.message)
    ignited = bool(len(solution.t_events[0]))
    end = float(solution.t[-1])
    times = np.linspace(0, end, samples)
    temperatures, progress = solution.sol(times)
    return dict(time_s=times, temperature_K=temperatures, induction=progress,
                residence_time_s=float(t_res), ignition_time_s=end if ignited else None,
                ignited=ignited, progress_at_stop=float(progress[-1]),
                k1_s_inv=k1, k2_s_inv=k2)


def boundary_temperature_K(params, air_K, velocity_m_s, pressure_Pa,
                           lower_K=300, upper_K=1800, initial_K=None):
    """Bracket the deterministic ignition boundary; do not extrapolate the bracket."""
    if lower_K >= upper_K: raise ValueError('Boundary bracket must increase')
    def score(temp):
        result = solve(params, temp, air_K, velocity_m_s, pressure_Pa, initial_K, samples=2)
        if result['ignited']:
            # Positive, continuous extension based on remaining residence time.
            return (result['residence_time_s']-result['ignition_time_s'])/result['residence_time_s']
        return result['progress_at_stop']-1
    lo, hi = score(lower_K), score(upper_K)
    if lo >= 0: return {'status':'at_or_below_lower_bound', 'temperature_K':None}
    if hi < 0: return {'status':'not_reached_within_bracket', 'temperature_K':None}
    root = brentq(score, lower_K, upper_K, xtol=1e-4)
    return {'status':'bracketed', 'temperature_K':float(root)}
