"""CPU-only screening of published predictions and held-person ridge."""
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
import pandas as pd
from profiles import load_profiles
from twin500_sd.constants import REF_DIR, UPSTREAM_DIR

OUT = Path(__file__).parent / 'analysis'
OUT.mkdir(exist_ok=True)
ROOT = UPSTREAM_DIR / 'results'


def official(study, prefix=''):
    path, = (ROOT/study).glob(prefix+'temperature_zero_*/meta analysis individual level.csv.gz')
    d = pd.read_csv(path)
    d['TWIN_ID'] = pd.to_numeric(d.TWIN_ID).astype(int)
    return d.pivot(index='TWIN_ID',columns=['respondent_type','variable_name'],values='value')


def features(ids):
    profiles = load_profiles(REF_DIR, set(ids))
    def encode(row):
        return {(k,v) if isinstance(v,str) else (k,): 1. if isinstance(v,str) else v
                for k,v in row.items()}
    for i in range(2):
        rows = [encode(profiles[j][i]) for j in ids]
        keys = sorted(set().union(*(r.keys() for r in rows)))
        # Columns absent in training are constant and disappear after centering.
        rr, cc, vv = [], [], []
        lookup = dict(zip(keys,range(len(keys))))
        for j,row in enumerate(rows):
            for k,v in row.items():
                rr.append(j)
                cc.append(lookup[k])
                vv.append(v)
        arr = csr_matrix((vv,(rr,cc)),shape=(len(ids),len(keys)))
        print(arr.shape,flush=True)
        yield arr


def predict(y, xs, seed, jobs=None, arms=None):
    # Partial ridge. Intercepts, assignment and optional job scores are unpenalized.
    z = np.ones((len(y),1))
    if arms is not None:
        z = np.column_stack([z,arms])
    if jobs is not None:
        z = np.column_stack([z,jobs])
    result = {k:np.empty_like(y) for k in xs}
    rng = np.random.default_rng(seed)
    groups = [np.arange(len(y))] if arms is None else [np.flatnonzero(arms==a) for a in (0,1)]
    for parts in zip(*(np.array_split(rng.permutation(g),5) for g in groups)):
        te = np.concatenate(parts)
        tr = np.setdiff1d(np.arange(len(y)),te)
        pinv = np.linalg.pinv(z[tr])
        yt = y[tr]-z[tr]@(pinv@y[tr])
        base = z[te]@(pinv@y[tr])
        for k,x in xs.items():
            if x is None:
                result[k][te] = base
                continue
            xt = x[tr]
            var = np.asarray(xt.power(2).mean(0)-np.square(xt.mean(0))).ravel()
            inv = np.divide(1.,var,out=np.zeros_like(var),where=var>1e-10)
            gram = (x.multiply(inv)@xt.T).toarray()
            # Equivalent to residualizing standardized features against z.
            gram -= z@(pinv@gram[tr])
            gram -= (gram@pinv.T)@z[tr].T
            coef = np.linalg.solve(gram[tr]+len(tr)*np.eye(len(tr)),yt)
            result[k][te] = base+gram[te]@coef
    return result


def main():
    data = {}
    for path in sorted(ROOT.glob('*/temperature_zero_*/meta analysis individual level.csv.gz')):
        study = path.parts[-3]
        d = official(study)
        demo = official(study,'demographics_only_')
        data[study] = pd.concat({'human':d.human,'GPT_full':d.twin,'GPT_demo':demo.twin},axis=1)
    ids = pd.Index(sorted(set().union(*(d.index for d in data.values()))))
    xs = dict(zip(['ridge_demo','ridge_full'],features(ids)))
    rows = []
    for study,d in data.items():
        masks = {}
        for item in d.human:
            ok = d.xs(item,axis=1,level=1).notna().all(axis=1)
            masks.setdefault(tuple(d.index[ok]),[]).append(item)
        for people,items in masks.items():
            ix = ids.get_indexer(people)
            y = d.human.loc[list(people),items].to_numpy(float)
            for seed in (42,43,44):
                pred = predict(y,{k:x[ix] for k,x in xs.items()},seed)
                for k in ('GPT_demo','GPT_full'):
                    pred[k] = d[k].loc[list(people),items].to_numpy(float)
                for j,item in enumerate(items):
                    row = dict(study=study,item=item,n=len(ix),seed=seed)
                    for k,v in pred.items():
                        row[k] = np.corrcoef(v[:,j],y[:,j])[0,1] if min(v[:,j].std(),y[:,j].std())>1e-10 else np.nan
                    rows.append(row)
        print(study,flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'screen_items.csv',index=False)


if __name__ == '__main__':
    main()
