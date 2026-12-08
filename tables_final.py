from pathlib import Path
import pandas as pd


#=========================
# Selected test results
#=========================

def selected_summary(results):

    selected = results.loc[(results['split'] == 'test') & results['selected']].copy()
    metrics = ['FoC', 'precision', 'recall', 'F1']
    summary = selected.groupby('variant')[metrics].agg(['mean', 'std'])
    summary.columns = [f'{stat}_{metric.lower()}' for metric, stat in summary.columns]
    return selected, summary.reset_index()


#=========================
# Paired comparisons
#=========================

def paired_comparison(results, same_r=False):

    test = results.loc[results['split'] == 'test']
    xgb = test.loc[(test['variant'] == 'wmwdd_xgb') & test['selected']]
    msm = test.loc[test['variant'] == 'wmwdd_msm']
    keys = ['bootstrap', 'r'] if same_r else ['bootstrap']
    
    if not same_r:
        msm = msm.loc[msm['selected']]
        
    columns = ['bootstrap', 'r', 'FoC', 'precision', 'recall', 'F1']
    paired = xgb[columns].merge(msm[columns], on=keys, suffixes=('_xgb', '_msm'), validate='one_to_one')
    
    for metric in ['FoC', 'precision', 'recall', 'F1']:
        paired['delta_' + metric] = paired[metric + '_xgb'] - paired[metric + '_msm']
        
    return paired


#=========================
# Selected hyperparameters
#=========================

def parameter_summary(selected, defaults):

    records = []
    
    for variant, parameters in defaults.items():
        subset = selected.loc[selected['variant'] == variant]
        for name in list(parameters) + ['r', 'epsilon', 'decimals']:
            records.append({'variant': variant, 'parameter': name, 'mean': subset[name].mean(), 'std': subset[name].std()})
            
    return pd.DataFrame(records)


def export_tables(tables, output):

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    
    for name, table in tables.items():
        table.to_csv(output / f'{name}.csv', index=False)
        table.to_latex(output / f'{name}.tex', index=False, float_format='%.4f', escape=True)
