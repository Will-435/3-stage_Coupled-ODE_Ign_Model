"""Export high-realism cleaned data and provisional nominal assignments."""
from pathlib import Path
import sys
import pandas as pd
from figure_catalogue import FIGURES
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'data/plot_corr_cov_files'))
from plot_common import INPUT_WORKBOOK, JSON_OUTPUT, CSV_OUTPUT, DATA, clean_trials, save_json


def main():
    raw = pd.read_excel(INPUT_WORKBOOK, sheet_name='data')
    data, rejected = clean_trials(raw)
    (DATA/'output').mkdir(parents=True, exist_ok=True)
    CSV_OUTPUT.mkdir(parents=True, exist_ok=True)
    data.to_csv(CSV_OUTPUT/'annotated_trials.csv', index=False)
    save_json(JSON_OUTPUT/'figure_functions.json', FIGURES)
    save_json(JSON_OUTPUT/'nominal_settings/annotated_trials.json', data.to_dict('records'))
    save_json(JSON_OUTPUT/'nominal_settings/assignment_summary.json', {
        'apparatus': 'high realism', 'valid_trials': len(data), 'invalid_row_ids': rejected.row_id.tolist(),
        'provisional_grouped_trials': int(data.candidate_group_eligible.sum()),
        'review_row_ids': data.loc[~data.candidate_group_eligible,'row_id'].tolist(),
        'status': 'Provisional candidates, not verified experimental-series settings'})
    save_json(JSON_OUTPUT/'nominal_settings/assignment_rules.json', {
        'source': 'INSANEDOC Tables 7–9, printed pp.73–75; general injection protocol Section 2.2.2, printed p.38',
        'velocity_targets_ftps': [0,1,2,4,6,8,11], 'velocity_max_offset_ftps': .5,
        'temperature_targets_f': [120,300,600], 'temperature_max_offset_f': 50,
        'pressure_targets_psia': [5,10,14.4,20], 'pressure_max_offset_psia': 1,
        'limits': 'Analyst assignment/review limits, not instrument uncertainty. Unique nearest only; ties remain unassigned.',
        'exceptions': '20 fps heading conflicts and no-bleed-air temperature sweep excluded from nominal curves; raw review plots retained.',
        'injection_defaults': 'Spray 8 ml/s, 5 s; stream 2 ml/s, 10 s only where unstated, explicitly inferred from GENERAL protocol; drip unknown.',
        'context': 'Direction, location, injection flow/duration, impingement and special conditions kept separate. Unknowns remain labelled unknown.'})
    print(f'High realism: {len(data)} valid trials; {int(data.candidate_group_eligible.sum())} provisional grouped; {int((~data.candidate_group_eligible).sum())} for review.')


if __name__ == '__main__':
    main()
