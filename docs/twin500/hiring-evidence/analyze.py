"""Paired hiring diagnostics, using saved outputs only."""
import numpy as np
import pandas as pd
from screen import OUT, official, features, predict
from score_conditions import ARMS, load_results, summarize


def pool(r):
    return np.tanh(np.arctanh(r).mean(axis=-1))


def main():
    ids,y,p,g,m = load_results()
    assert len(ids)==999 and g.sum()==502
    ix = pd.Index(list(map(int,ids)))
    donor = pd.Index(ids).get_indexer(m.xs('other',level=1).loc[ids].source_pid.astype(int).astype(str))
    assert sorted(donor)==list(range(len(ids))) and (donor!=np.arange(len(ids))).all() and (g[donor]==g).all()
    assert (m.xs('own',level=1).loc[ids].source_pid.astype(int)==ix).all()
    jobs = p[-1]
    items = [f'job{j}_item{i}' for j in range(1,5) for i in range(1,9)]
    models = dict(zip(ARMS,p))
    for k,prefix in [('GPT_full',''),('GPT_demo','demographics_only_')]:
        d = official('hiring_algorithms',prefix)
        np.testing.assert_array_equal(d.human.loc[ix,items],np.column_stack([jobs,y]))
        models[k] = d.twin.loc[ix,items[16:]].to_numpy(float)
    xs = dict(zip(['demo','full'],features(ix)))
    splits = []
    for seed in (42,43,44):
        fits = predict(y,xs,seed,arms=g)
        fits.update(predict(y,{'jobs':None,'jobs_demo':xs['demo'],'jobs_full':xs['full']},seed,jobs,g))
        for k,v in fits.items():
            if seed==42:
                models[k] = v
            r = summarize(y,[v],g)[0]
            splits.append(dict(seed=seed,model=k,all=pool(r),personal=pool(r.reshape(2,8)[:,:2].flatten()),
                               process=pool(r.reshape(2,8)[:,2:].flatten())))
    pd.DataFrame(splits).to_csv(OUT/'hiring_splits.csv',index=False)
    models['source_mean'] = np.repeat(jobs.mean(1,keepdims=True),16,axis=1)
    models['own_mean'] = np.repeat(p[1].mean(1,keepdims=True),16,axis=1)
    names = list(models)
    arr = np.stack([y,*models.values()])
    assert np.isfinite(arr).all()
    delta = arr[:,:,:8]-arr[:,:,8:]
    rel = arr.reshape(len(arr),-1,2,8)
    rel = (rel-rel.mean(-1,keepdims=True)).reshape(arr.shape)
    rel[-2:] = 0  # Both scalar baselines have exactly zero within-job variance.
    both = np.concatenate([arr,delta,rel],axis=2)
    centered = arr.copy()
    for b in (True,False):
        centered[:,g==b] -= centered[:,g==b].mean(1,keepdims=True)
    diag = []
    for k,x,c in zip(names,arr[1:],centered[1:]):
        diag.append(dict(model=k,mae=np.abs(x-y).mean(),rmse=np.sqrt(((x-y)**2).mean()),
                         mean_bias=(x-y).mean(),sd_ratio=(c.std(0)/centered[0].std(0)).mean()))
    pd.DataFrame(diag).to_csv(OUT/'errors.csv',index=False)
    rng = np.random.default_rng(42)
    draws = [summarize(both[0],both[1:],g)]
    for _ in range(2000):
        a = np.concatenate([rng.choice(t,len(t)) for t in (np.flatnonzero(g),np.flatnonzero(~g))])
        draws.append(summarize(both[0,a],both[1:,a],g[a]))
    rs = np.array(draws)
    np.testing.assert_allclose(rs[0,:,:16],summarize(y,arr[1:],g))
    cols = items[16:]+[f'difference_{i}' for i in range(1,9)]+['relative_'+k for k in items[16:]]
    pd.DataFrame(rs[0].T,index=cols,columns=names).to_csv(OUT/'items.csv')
    mask = np.arange(16)%8<2
    blocks = {'all':np.arange(16),'personal':np.where(mask)[0],'process':np.where(~mask)[0],
              'difference_personal':[16,17],'difference_process':np.arange(18,24),'relative':np.arange(24,40)}
    blocks.update({f'item{i+1}':[i,i+8] for i in range(8)})
    blocks.update({f'difference{i+1}':[16+i] for i in range(8)})
    results = []
    for label,idx in blocks.items():
        scores = pool(rs[:,:,idx])
        if label=='personal':
            personal = scores
        values = dict(zip(names,scores.T))
        for left,right in [('own','own_mean'),('own','source_mean'),('carry_forward','source_mean'),('own','other'),('own','profile'),('other','profile'),('own','carry_forward'),
                           ('profile','carry_forward'),('GPT_full','carry_forward'),('GPT_full','GPT_demo'),
                           ('full','demo'),('jobs_full','jobs'),('jobs_full','jobs_demo'),('jobs_demo','jobs')]:
            values[left+'-'+right] = values[left]-values[right]
            if label=='process':
                values['process_minus_personal_'+left+'-'+right] = values[left+'-'+right]-(personal[:,names.index(left)]-personal[:,names.index(right)])
        for k,v in values.items():
            valid = v[1:][np.isfinite(v[1:])]
            lo,hi = np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
            results.append(dict(block=label,measure=k,estimate=v[0],lo=lo,hi=hi,valid=np.isfinite(v[1:]).sum()))
    pd.DataFrame(results).to_csv(OUT/'paired.csv',index=False)
    # Donor alignment measures sensitivity to the supplied ratings, not accuracy.
    shift = p[1]-p[2]
    diff = jobs-jobs[donor]
    rows = []
    for label in ('all','personal','process'):
        j = blocks[label]
        rows.append(dict(block=label,changed=(shift[:,j]!=0).mean(),mean_abs_shift=np.abs(shift[:,j]).mean(),
                         slope=(shift[:,j]*diff[:,j]).sum()/(diff[:,j]**2).sum(),
                         alignment=pool(summarize(diff,[shift],g)[0,j])))
    pd.DataFrame(rows).to_csv(OUT/'sensitivity.csv',index=False)


if __name__=='__main__':
    main()
