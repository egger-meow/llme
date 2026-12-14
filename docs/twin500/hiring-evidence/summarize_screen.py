"""Apply matched-outcome checks to screen.py results. No model fitting."""
import numpy as np
import pandas as pd
from screen import OUT, official


def main():
    df = pd.read_csv(OUT/'screen_items.csv')
    assert len(df)==163*3 and not df.duplicated(['study','item','seed']).any()
    conflicts = {}
    for study in df.study.unique():
        a = official(study).human
        b = official(study,'demographics_only_').human
        for k,v in (a-b).abs().gt(1e-9).sum().items():
            conflicts[study,k] = v
    keys = ['ridge_demo','ridge_full','GPT_demo','GPT_full']
    df['human_conflicts'] = [conflicts[s,k] for s,k in zip(df.study,df.item)]
    df['common'] = (df[keys].notna().all(axis=1)&df.human_conflicts.eq(0)).groupby([df.study,df.item]).transform('all')
    df.to_csv(OUT/'screen_checked.csv',index=False)
    for label,sub,models in [('common',df[df.common],keys),('ridge',df,keys[:2])]:
        idx = [sub.study,sub.seed]
        s = np.tanh(np.arctanh(sub[models]).groupby(idx).mean())
        s['items'] = sub.groupby(idx).size()
        for k in models[::2]:
            name = k.split('_')[0]
            s[name+'_gain'] = s[name+'_full']-s[name+'_demo']
        s.to_csv(OUT/f'{label}_seeds.csv')
        result = s.groupby(level=0).mean()
        result.to_csv(OUT/f'{label}_studies.csv')
        print(label, result['items'].sum(),len(result))
        print(s.groupby(level=1).ridge_gain.agg(['median',lambda a:(a>0).sum()]))
        if label=='common':
            print(result.round(3).to_string())
            print(result.corr().loc[['ridge_full','ridge_gain'],['GPT_full','GPT_gain']])
            print(df[(~df.common)&(df.seed==42)].to_string(index=False))


if __name__=='__main__':
    main()
