"""Pandas preparation and exports only. Every drawing command lives in a fuel file."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from nominal_settings import assign_nominal_settings

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
INPUT_WORKBOOK = DATA / 'input/App_A.xlsx'
JSON_OUTPUT = DATA / 'output/json'
CSV_OUTPUT = DATA / 'output/csv'
MEASUREMENTS = ['duct_temp_f', 'vent_air_velocity_ftps', 'vent_air_temp_f', 'vent_air_press_psia']
VARIABLES = ['surface_temp_c', 'air_velocity_m_s', 'air_temp_c', 'pressure_kpa']
CONTEXT = ['direction_group', 'location_group', 'analysis_flow_ml_s', 'analysis_duration_s',
           'impingement_group', 'special_group']


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = json.loads(pd.Series([value]).to_json(date_format='iso'))['0']
    path.write_text(json.dumps(cleaned, indent=2, allow_nan=False) + '\n')


def clean_trials(raw):
    df = raw.loc[raw['test_article'].eq('high realism')].copy()
    df['fuel'] = df['fuel'].astype(str).str.replace(r'\.0$', '', regex=True).str.strip()
    for column in MEASUREMENTS:
        df[column] = pd.to_numeric(df[column], errors='coerce')
    df['fire_ignite'] = df['fire_ignite'].astype('string').str.strip().str.upper()
    valid = (np.isfinite(df[MEASUREMENTS]).all(axis=1) & df['vent_air_velocity_ftps'].ge(0)
             & df['vent_air_press_psia'].gt(0) & df['fire_ignite'].isin(['F','N']))
    rejected = df.loc[~valid].copy()
    df = assign_nominal_settings(df.loc[valid].copy())
    df['surface_temp_c'] = (df['duct_temp_f'] - 32) * 5 / 9
    df['air_temp_c'] = (df['vent_air_temp_f'] - 32) * 5 / 9
    df['air_velocity_m_s'] = df['vent_air_velocity_ftps'] * .3048
    df['pressure_kpa'] = df['vent_air_press_psia'] * 6.894757293168
    df['direction_group'] = df['spray_direction'].fillna('not_applicable')
    # Unstated spray direction must not be confused with stream/drip direction.
    df.loc[df['release_method'].eq('spray') & df['spray_direction'].isna(), 'direction_group'] = 'not_recorded'
    df['location_group'] = df['location'].astype('string').fillna('not recorded')
    df['impingement_group'] = df['impingement'].fillna('not recorded')
    df['special_group'] = df['special_condition'].fillna('standard')
    df['analysis_flow_ml_s'] = df['flow_rate_ml_s']
    df['analysis_duration_s'] = df['injection_time_s']
    # Section 2.2.2, printed p.38: GENERAL protocol, not per-trial confirmation.
    df['injection_basis'] = np.where(df['flow_rate_ml_s'].notna() & df['injection_time_s'].notna(),
                                    'explicit heading', 'general protocol inferred or unavailable')
    df.loc[df.release_method.eq('spray'), 'analysis_flow_ml_s'] = df.loc[df.release_method.eq('spray'), 'flow_rate_ml_s'].fillna(8.)
    df.loc[df.release_method.eq('spray'), 'analysis_duration_s'] = df.loc[df.release_method.eq('spray'), 'injection_time_s'].fillna(5.)
    df.loc[df.release_method.eq('stream'), 'analysis_flow_ml_s'] = df.loc[df.release_method.eq('stream'), 'flow_rate_ml_s'].fillna(2.)
    df.loc[df.release_method.eq('stream'), 'analysis_duration_s'] = df.loc[df.release_method.eq('stream'), 'injection_time_s'].fillna(10.)
    df['candidate_group_eligible'] = df[['nominal_velocity_ftps','nominal_air_temp_f','nominal_pressure_psia']].notna().all(axis=1) & ~df['nominal_velocity_status'].str.contains('conflict', na=False)
    df['grouping_status'] = 'PROVISIONAL: report-level candidates; experimental-series verification required'
    return df, rejected


def prepare_panels(data, combined=False):
    """Each panel fixes pressure and physical context; each line fixes air temperature and direction.

    Never pool directions to choose a minimum. Combined figures display the same
    distinct direction-specific curves in one PNG. Empty Cartesian cells are omitted from figures.
    """
    eligible = data.loc[data['candidate_group_eligible']].copy()
    if eligible.empty:
        return []
    pressures = sorted(eligible.nominal_pressure_psia.unique())
    panels = []
    context_columns = [c for c in CONTEXT if c != 'direction_group'] if combined else CONTEXT
    for key, group in eligible.groupby(context_columns, dropna=False, sort=True):
        context = dict(zip(context_columns, key))
        if combined:
            context['direction_group'] = 'combined directions'
        for pressure in pressures:
            part = group.loc[group.nominal_pressure_psia.eq(pressure)]
            if part.empty:
                continue
            lines = []
            for (temperature, direction), trials in part.groupby(['nominal_air_temp_f', 'direction_group'], sort=True):
                fires = trials.loc[trials.fire_ignite.eq('F')]
                minima = (fires.sort_values(['nominal_velocity_ftps','duct_temp_f','row_id'])
                          .drop_duplicates('nominal_velocity_ftps').sort_values('nominal_velocity_ftps').copy())
                other_fires = fires.loc[~fires.row_id.isin(minima.row_id)].copy()
                lines.append({'direction': direction, 'temperature_f': float(temperature), 'pressure_psia': float(pressure),
                              'fires': other_fires, 'no_fires': trials.loc[trials.fire_ignite.eq('N')].copy(),
                              'minima': minima, 'trials': trials})
            loc = context['location_group']
            flow = context['analysis_flow_ml_s']; duration = context['analysis_duration_s']
            title = (f"{context['direction_group']} | location {loc} | P ≈ {pressure:g} psia\n"
                     f"Flow {flow:g} ml/s; duration {duration:g} s\n"
                     f"{context['special_group']}; impingement {context['impingement_group']}")
            panels.append({'context': context, 'pressure_psia': float(pressure), 'lines': lines,
                           'title': title, 'row_ids': part.row_id.tolist()})
    return panels


def check_layout(panels, expected):
    signature = [(p['context'], p['pressure_psia'], [(l['temperature_f'], l['direction']) for l in p['lines']]) for p in panels]
    serial = json.loads(pd.Series([signature]).to_json())['0']
    actual = hashlib.sha256(json.dumps(serial, sort_keys=True).encode()).hexdigest() if isinstance(expected, str) else serial
    if actual != expected:
        raise ValueError('Experimental groups changed: update the explicit plotting blocks before drawing this layout.')


def export_selection(data, rejected, panels, output, figure_names):
    output.mkdir(parents=True, exist_ok=True)
    jf = JSON_OUTPUT / output.relative_to(DATA/'output')
    review = data.loc[~data.candidate_group_eligible]
    csv_folder = CSV_OUTPUT / output.relative_to(DATA/'output')
    csv_folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(csv_folder/'filtered_trials.csv', index=False)
    review.to_csv(csv_folder/'review_trials.csv', index=False)
    records = []
    for number, panel in enumerate(panels):
        lines = []
        for line in panel['lines']:
            trials = line['trials']
            tiers = []
            for velocity, tier in trials.groupby('nominal_velocity_ftps', sort=True):
                fire = tier.loc[tier.fire_ignite.eq('F')].sort_values(['duct_temp_f','row_id'])
                tiers.append({'nominal_velocity_ftps': velocity, 'trial_row_ids': tier.row_id.tolist(),
                              'minimum_row_id': None if fire.empty else int(fire.iloc[0].row_id),
                              'minimum_surface_temp_c': None if fire.empty else float(fire.iloc[0].surface_temp_c)})
            lines.append({'nominal_air_temp_f': line['temperature_f'], 'direction': line['direction'], 'groups': tiers,
                          'knots': line['minima'][['row_id','surface_temp_c','nominal_velocity_ftps']].to_dict('records')})
        records.append({'panel': number, 'context': panel['context'], 'pressure_psia': panel['pressure_psia'],
                        'trial_row_ids': panel['row_ids'], 'lines': lines})
    save_json(jf/'filtered_trials.json', data.to_dict('records'))
    save_json(jf/'comparison_layout.json', records)
    bubble_records = []
    for figure in prepare_temperature_bubbles(data):
        bubble_records.append({'nominal_air_temp_f': figure['temperature_f'], 'panels': [
            {'context': panel['context'], 'pressure_psia': panel['pressure_psia'],
             'bubbles': panel['bubbles'].to_dict('records'),
             'minimum_row_ids': panel['lines'][0]['minima'].row_id.tolist()} for panel in figure['panels']]})
    save_json(jf/'bubble_groups.json', bubble_records)
    save_json(jf/'summary.json', {'retained_trials': len(data), 'candidate_grouped_trials': int(data.candidate_group_eligible.sum()),
                               'review_row_ids': review.row_id.tolist(), 'invalid_row_ids': rejected.row_id.tolist(),
                               'interpretation': 'Provisional descriptive observed minima, not verified setpoints or ignition probabilities'})
    save_json(jf/'generated_files.json', figure_names + ['filtered_trials.csv','review_trials.csv','readme.md','filtered_trials.json','comparison_layout.json','bubble_groups.json','summary.json','generated_files.json'])
    gaps = []
    eligible = data.loc[data.candidate_group_eligible]
    if not eligible.empty:
        columns = [c for c in CONTEXT if c != 'direction_group'] if output.name == 'combined' else CONTEXT
        for key, group in eligible.groupby(columns, dropna=False, sort=True):
            for pressure in sorted(eligible.nominal_pressure_psia.unique()):
                if not group.nominal_pressure_psia.eq(pressure).any():
                    gaps.append(f'**no matching data**: omitted pressure {pressure:g} psia for context {dict(zip(columns, key))}.')
    if data.empty:
        gaps.append('**no matching data** for this fuel/release/direction combination.')
    for number, panel in enumerate(panels):
        if not panel['lines']:
            gaps.append(f"Panel {number+1}: **no matching data** at this context and pressure.")
        for line in panel['lines']:
            if line['minima'].empty:
                gaps.append(f"Panel {number+1}, {line['temperature_f']:g}°F: **no matching data with ignition**; no minimum can be drawn.")
    text = (f'# High-realism comparison\n\n{len(data)} valid trials; {int(data.candidate_group_eligible.sum())} in provisional nominal groups; {len(review)} require review.\n\n'
            'Empty panels and empty figures are not printed; non-ignition-only panels remain because they contain observations. '
            'Axes: measured surface temperature (°C) versus candidate nominal air velocity (m/s). '
            'Dots: fire; crosses: no fire; hollow circles/lines: observed minimum at each candidate velocity. '
            'The connected hollow circles form the observed minimum-ignition curve, matching the simple-duct graph format. Minimum means leftmost fire at the SAME velocity and held conditions, not the lowest vertical point. '
            'Lines connect observed minima only; they do not assign probability or prove a safety threshold.\n\n'
            'Bubble figures use red ignition circles and blue no-ignition crosses, with one nominal air temperature named in each PNG. '
            'Combined bubble figures retain separate pressure/context/direction panels; upstream/downstream minima are never pooled. '
            'Locations, stated flow/duration, impingement and special conditions are held separate. '
            'Missing spray/stream injection settings use the general report protocol, explicitly labelled inferred. '
            'Other unknown conditions remain unknown. High-realism heating is hot air per the report, though the workbook heating column is blank.\n\n'
            'All nominal assignments are provisional nearest report levels, not verified per-trial commands. '
            'Open bubble_air_temperature_<nominal>F.png for one-temperature bubble comparisons; each panel fixes pressure and context, with directions separated. Bubble/symbol area is proportional to same-outcome trial count at the exact plotted coordinate; red circles denote fire, blue crosses denote no fire, and hollow black circles joined by lines mark minima. Mixed outcomes overlap. No bins, smoothing, zones or ignition probabilities are inferred. The older all-temperature line graphs and review PNGs have been retired; only temperature-named bubble graphs are generated. Supporting filtered_trials.csv and review_trials.csv are stored separately under data/output/csv/ in the matching fuel/release/direction directory. Unassigned review trials remain in the supporting CSV/JSON data and do not receive an invented nominal-temperature plot. '
            'JSON audit records live in data/output/json under the matching relative directory.\n\n' + '\n'.join(gaps) + '\n')
    (output/'readme.md').write_text(text)


def export_matrices(data, output, correlation, covariance):
    output.mkdir(parents=True, exist_ok=True)
    jf = JSON_OUTPUT / output.relative_to(DATA/'output')
    save_json(jf/'matrices.json', {'row_ids': data.row_id.tolist(), 'columns': VARIABLES,
                                 'correlation': correlation.to_dict(), 'sample_covariance': covariance.to_dict()})
    save_json(jf/'generated_files.json', ['matrices.json','readme.md','generated_files.json'])
    (output/'readme.md').write_text('# Pooled high-realism matrices\n\nAll valid high-realism trials for this fuel, pooling release methods and directions. Measured SI variables only. Numeric Pearson correlation and sample covariance (n−1) are retained under data/output/json; matrix PNGs are retired so only bubble images remain. These pooled associations do not isolate causal effects. No simple-duct trials included.\n')


def prepare_temperature_bubbles(data):
    """One figure per candidate air temperature; no temperature bins or smoothing.

    Count repeated exact measured surface temperatures at the same candidate
    velocity, pressure, direction and physical context. No nearby temperatures
    or directions are combined to manufacture zones.
    """
    figures = []
    eligible = data.loc[data.candidate_group_eligible]
    for temperature, group in eligible.groupby('nominal_air_temp_f', sort=True):
        panels = prepare_panels(group, combined=False)
        for panel in panels:
            line = panel['lines'][0]  # Temperature and direction are fixed here.
            trials = line['trials']
            bubbles = (trials.groupby(['surface_temp_c','nominal_velocity_m_s'], sort=True)
                       .agg(n_trials=('row_id','size'),
                            n_fire=('fire_ignite', lambda values: int(values.eq('F').sum())),
                            row_ids=('row_id',list)).reset_index())
            bubbles['n_no_fire'] = bubbles.n_trials - bubbles.n_fire
            bubbles['observed_fire_fraction'] = bubbles.n_fire / bubbles.n_trials
            coordinates = pd.MultiIndex.from_frame(bubbles[['surface_temp_c','nominal_velocity_m_s']])
            minima = pd.MultiIndex.from_frame(line['minima'][['surface_temp_c','nominal_velocity_m_s']])
            bubbles['minimum_coordinate'] = coordinates.isin(minima)
            panel['bubbles'] = bubbles
            panel['fire_bubbles'] = bubbles.loc[bubbles.n_fire.gt(0) & ~bubbles.minimum_coordinate].copy()
            panel['no_fire_bubbles'] = bubbles.loc[bubbles.n_no_fire.gt(0)].copy()
            panel['minimum_bubbles'] = bubbles.loc[bubbles.minimum_coordinate].copy()
        figures.append({'temperature_f': float(temperature), 'panels': panels})
    return figures
