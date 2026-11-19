"""Run from VS Code or: python predict.py --config demo_config.json"""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import Parameters, solve, boundary_temperature_K

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT/'demo_config.json')
    parser.add_argument('--surface-C', type=float)
    parser.add_argument('--air-C', type=float)
    parser.add_argument('--velocity', type=float)
    parser.add_argument('--pressure-kPa', type=float)
    parser.add_argument('--out', type=Path, default=ROOT/'results')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    p = Parameters(**config['parameters'])
    c = config['conditions'].copy()
    for key, value in [('surface_C', args.surface_C), ('air_C', args.air_C),
                       ('velocity_m_s', args.velocity), ('pressure_kPa_abs', args.pressure_kPa)]:
        if value is not None: c[key] = value
    r = solve(p, c['surface_C']+273.15, c['air_C']+273.15,
              c['velocity_m_s'], c['pressure_kPa_abs']*1000)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {k:v for k,v in r.items() if k not in ('time_s','temperature_K','induction')}
    summary['conditions'] = c
    summary['parameter_status'] = config['parameter_status']
    summary['boundary'] = boundary_temperature_K(p, c['air_C']+273.15,
                            c['velocity_m_s'], c['pressure_kPa_abs']*1000)
    (args.out/'prediction.json').write_text(json.dumps(summary, indent=2))
    with (args.out/'trajectory.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['time_s','mixture_temperature_K','induction_progress'])
        writer.writerows(zip(r['time_s'],r['temperature_K'],r['induction']))
    fig, axes = plt.subplots(2,1,figsize=(8,6),sharex=True)
    axes[0].plot(r['time_s'],r['temperature_K']-273.15)
    axes[0].axhline(c['surface_C'],ls=':',color='gray',label='Surface temperature')
    axes[0].set_ylabel('Mixture temperature (°C)')
    axes[0].legend()
    axes[1].plot(r['time_s'],r['induction'])
    axes[1].axhline(1,ls='--',color='gray',label='Ignition criterion I = 1')
    for ax in axes:
        ax.axvline(r['residence_time_s'],ls=':',color='tab:red',label='Residence limit')
        ax.grid(alpha=.2)
    axes[1].set(xlabel='Time (s)',ylabel='Induction progress I')
    axes[1].legend()
    fig.suptitle('Merged ODE model — illustrative parameters, not calibrated')
    fig.tight_layout()
    fig.savefig(args.out/'trajectory.png',dpi=180)
    print(json.dumps(summary,indent=2))

if __name__ == '__main__': main()
