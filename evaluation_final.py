import numpy as np
import pandas as pd
from scipy.integrate import trapezoid


#=========================
# Candidate evaluation
#=========================

def candidate_metrics(candidates, truth, num_products):

    detected = len(set(candidates) & set(truth))
    pc = detected / max(1, len(truth))
    pq = detected / max(1, len(candidates))
    foc = len(candidates) / max(1, num_products * (num_products - 1) / 2)
    f1_star = 2 * pc * pq / max(pc + pq, 1e-15)

    return {'FoC': foc, 'PC': pc, 'PQ': pq, 'F1_star': f1_star}


#=========================
# Mean bootstrap curves
#=========================

def common_grid(curves, limit=1.0):

    lower = max(x.min() for x, y in curves)
    upper = min(limit, min(x.max() for x, y in curves))

    if upper <= lower:
        raise ValueError('No common FoC interval')

    points = [np.array([lower, upper])]
    for x, y in curves:
        points.append(x[(x > lower) & (x < upper)])

    return np.unique(np.concatenate(points))


def mean_bootstrap_curve(frame, metric, num_bootstraps=5):

    curves = []
    
    for bootstrap, group in frame.groupby('bootstrap'):
        curve = group.groupby('FoC')[metric].mean().sort_index()
        curves.append((curve.index.to_numpy(), curve.to_numpy()))

    if len(curves) != num_bootstraps:
        raise ValueError('Unexpected number of bootstraps')

    grid = common_grid(curves)
    values = np.array([np.interp(grid, x, y) for x, y in curves])

    return grid, values.mean(axis=0), values.std(axis=0, ddof=1)


def mean_lsh_curves(frame, prevalences, num_bootstraps=5):

    curves = []
    bootstrap_prevalences = []

    for bootstrap, group in frame.groupby("bootstrap"):
        curve = (group.groupby("FoC")["PC"].mean().sort_index())

        foc = curve.index.to_numpy()
        pc = curve.to_numpy()

        curves.append((foc, pc))

        bootstrap_prevalences.append(prevalences[bootstrap])

    grid = common_grid(curves)
    positive_grid = grid[grid > 0]

    if len(positive_grid) > 0:
        dense_grid = np.geomspace(positive_grid.min(), grid.max(), 2000)
        grid = np.unique(np.concatenate([grid, dense_grid]))

    # Interpolate PC for each bootstrap
    pc_values = np.array([np.interp(grid, foc, pc) for foc, pc in curves])
    prevalence_values = np.asarray(bootstrap_prevalences)[:, None]

    # Derive PQ and F1* from earlier compuations
    pq_values = np.divide(pc_values * prevalence_values, grid, out=np.zeros_like(pc_values), where=grid > 0)
    f1_star_values = np.divide(2 * pc_values * pq_values, pc_values + pq_values, out=np.zeros_like(pc_values), where=(pc_values + pq_values) > 0)

    results = {}

    for metric, values in [
        ("PC", pc_values),
        ("PQ", pq_values),
        ("F1_star", f1_star_values)
    ]:

        results[metric] = (grid, values.mean(axis=0), values.std(axis=0, ddof=1))

    return results


#=========================
# Literature curves
#=========================

def literature_curve(literature, metric):

    if metric == 'F1_star':
        pc_x, pc_y = literature_curve(literature, 'PC')
        pq_x, pq_y = literature_curve(literature, 'PQ')
        grid = common_grid([(pc_x, pc_y), (pq_x, pq_y)])
        pc = np.interp(grid, pc_x, pc_y)
        pq = np.interp(grid, pq_x, pq_y)
        values = np.divide(2 * pc * pq, pc + pq, out=np.zeros_like(pc), where=(pc + pq) > 0)
        return grid, values

    figures = {'PC': 2, 'PQ': 3, 'F1': 5}
    subset = literature.loc[(literature['method'] == 'MSMP+') & (literature['metric'] == metric) & (literature['figure'] == figures[metric])]
    curve = subset.groupby('FoC')['value'].mean().sort_index()
    
    if len(curve) < 2:
        raise ValueError(f'Missing literature curve: {metric}')

    return curve.index.to_numpy(), curve.to_numpy()
    

def build_curves(results, literature, prevalences, split="test"):

    metrics = [
        "PC",
        "PQ",
        "F1_star",
        "F1",
        "precision",
        "recall"
    ]

    curves = {metric: {} for metric in metrics}

    split_prevalences = {bootstrap: prevalence for (bootstrap, split_name), prevalence in prevalences.items() if split_name == split}

    for variant in ["wmwdd_msm", "wmwdd_xgb"]:
        frame = results.loc[(results["split"] == split) & (results["variant"] == variant)]
        lsh_curves = mean_lsh_curves(frame, split_prevalences)
        for metric in ["PC", "PQ", "F1_star"]:
            curves[metric][variant] = (lsh_curves[metric])
        for metric in ["F1", "precision", "recall"]:
            curves[metric][variant] = (mean_bootstrap_curve(frame, metric))

    if literature is not None:
        for metric in ["PC", "PQ", "F1"]:
            x, y = literature_curve(literature, metric)
            curves[metric]["msmp_plus"] = (x, y, np.full_like(y, np.nan))

    return curves


#=========================
# Common-support AUC
#=========================

def compare_auc(curves):

    records = []
    for metric in ['PC', 'PQ', 'F1_star', 'F1']:
        limits = [0.01, 0.05, 0.10, 0.20]
        if metric in ['PC', 'F1']:
            limits.append(1.0)

        series = curves[metric]
        lower = max(x.min() for x, y, sd in series.values())
        upper = min(x.max() for x, y, sd in series.values())

        for limit in limits:
            if min(limit, upper) <= lower:
                continue

            grid = common_grid([(x, y) for x, y, sd in series.values()], limit)
            width = grid[-1] - grid[0]
            record = {'metric': metric, 'requested_upper': limit, 'lower': grid[0], 'upper': grid[-1]}

            for name, (x, y, sd) in series.items():
                auc = trapezoid(np.interp(grid, x, y), grid)
                record['auc_' + name] = auc
                record['nauc_' + name] = auc / width
            for name in ['wmwdd_msm', 'wmwdd_xgb']:
                baseline = record.get('nauc_msmp_plus', np.nan)
                record[name + '_vs_msmp_plus_pct'] = (100 * (record['nauc_' + name] / baseline - 1) if baseline > 0 else np.nan)

            baseline = record['nauc_wmwdd_msm']
            record['xgb_vs_msm_pct'] = (100 * (record['nauc_wmwdd_xgb'] / baseline - 1) if baseline > 0 else np.nan)
            records.append(record)

    return pd.DataFrame(records)


def fixed_foc(curves, budgets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 0.8)):

    records = []
    for metric, series in curves.items():
        for budget in budgets:
            record = {'metric': metric, 'FoC': budget}
            for name, (x, y, sd) in series.items():
                value = np.nan
                if x.min() <= budget <= x.max():
                    value = np.interp(budget, x, y)
                record[name] = value
            records.append(record)

    return pd.DataFrame(records)
