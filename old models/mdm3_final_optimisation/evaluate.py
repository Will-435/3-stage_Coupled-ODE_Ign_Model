"""Nested leave-one-date-out evaluation; cutoff selected inside each outer fold."""
from functools import lru_cache
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train import fit, predict

ROOT = Path(__file__).resolve().parent
TARGETS = (90, 95, 100)


def main():
    d = pd.read_csv(ROOT / 'data/trials.csv')
    assert d.trial_id.is_unique
    dates = tuple(sorted(d.test_date.unique()))
    group, y = d.test_date.to_numpy(), d.fire.to_numpy()
    x = np.column_stack([
        d.air_pressure_psia * 6894.757293, d.air_velocity_ft_s * .3048,
        (d.air_temp_F - 32) * 5/9 + 273.15, (d.duct_temp_F - 32) * 5/9 + 273.15,
    ])

    @lru_cache(None)
    def fitted(excluded):
        keep = ~np.isin(group, excluded)
        assert set(y[keep]) == {0, 1}
        z, _ = fit(x[keep], y[keep])
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=3000))
        lr.fit(x[keep], y[keep])
        return z, lr

    def scores(mask, excluded):
        z, lr = fitted(tuple(sorted(excluded)))
        return {'ode': predict(x[mask], z), 'logistic': lr.predict_proba(x[mask])[:, 1]}

    rows, cuts = [], []
    for outer in dates:
        print(f'Outer held-out date: {outer}', flush=True)
        outer_mask = group == outer
        inner = {name: [] for name in ('ode', 'logistic')}
        for date in dates:
            if date != outer:
                mask = group == date
                for name, p in scores(mask, (outer, date)).items():
                    inner[name].extend(p[y[mask] == 1])
        out = d.loc[outer_mask, ['trial_id', 'test_date', 'fire']].copy()
        out['fixed_200c_flag'] = ((d.loc[outer_mask, 'duct_temp_F'] - 32) * 5/9 >= 200).astype(int)
        for name, p in scores(outer_mask, (outer,)).items():
            out[name + '_probability'] = p
            out[name + '_50_flag'] = (p >= .5).astype(int)
            ordered = np.sort(inner[name])[::-1]
            assert len(ordered) == y[~outer_mask].sum()
            for target in TARGETS:
                required = ceil(target * len(ordered) / 100)
                cut = float(ordered[required - 1])
                achieved = np.count_nonzero(ordered >= cut)
                assert achieved >= required
                out[f'{name}_target{target}_flag'] = (p >= cut).astype(int)
                cuts.append(dict(test_date=outer, model=name, target_pct=target, cutoff=cut,
                                 inner_detected=int(achieved), inner_fires=len(ordered)))
        rows.append(out)

    pred = pd.concat(rows, ignore_index=True)
    assert len(pred) == len(d) and set(pred.trial_id) == set(d.trial_id)
    pred.to_csv(ROOT / 'data/nested_predictions.csv', index=False)
    pd.DataFrame(cuts).to_csv(ROOT / 'data/fold_cutoffs.csv', index=False)
    summary = []
    for case, frame in [('All dates', pred), *pred.groupby('test_date')]:
        for column in pred.filter(regex='_flag$'):
            actual, flag = frame.fire == 1, frame[column] == 1
            tp, fn, fp = (int(a.sum()) for a in (actual & flag, actual & ~flag, ~actual & flag))
            summary.append(dict(date=case, policy=column.removesuffix('_flag'), detected=tp,
                                missed=fn, false_flags=fp, true_negatives=int((~actual & ~flag).sum()),
                                detection_rate=tp/(tp+fn) if tp+fn else np.nan))
    result = pd.DataFrame(summary)
    result.to_csv(ROOT / 'data/screening_metrics.csv', index=False)
    print(result[result.date == 'All dates'].to_string(index=False))

if __name__ == '__main__':
    main()
