"""Compare identical respondents and outcomes from three scored T=0 runs."""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from twin500_sd.constants import EXCLUDED_OUTCOMES, RUNS_DIR
from twin500_sd.finetune_eval import _load_qwen_sub100_ind, outcome_arm_for_pid
from twin500_sd.report_fig17 import compute_vector_metrics_full, fisher_z_average, load_dv_summary

out = Path(__file__).resolve().parent
manifest = json.loads((out.parent / "2026-12-07-finetune/split_manifest.json").read_text())
runs = {"Base": "qwen35-9b-t0-nothink", "FT-64": "qwen35-9b-ft64-t0-nothink",
        "Answer-only": "qwen35-9b-ft64-answer-only-t0-nothink"}
rows = []
bootstrap_rows = []
status_rows = []
scales = load_dv_summary()
for study, cohort in manifest["eval_studies"].items():
    tables = []
    hashes = None
    complete = set(cohort["pids"])
    for name, run in runs.items():
        with sqlite3.connect(RUNS_DIR / run / study / "records.sqlite") as db:
            records = db.execute("select pid,input_sha256,status from responses").fetchall()
        prompts = {p: h for p,h,s in records if p in cohort["pids"]}
        for pid, _, status in records:
            if pid in cohort["pids"]:
                status_rows.append(dict(study=study,model=name,arm=cohort["pid_arms"][pid],status=status))
        assert set(prompts) == set(cohort["pids"]), (study, name, len(prompts))
        assert hashes is None or prompts == hashes, (study, name, "prompt mismatch")
        hashes = prompts
        data, _ = _load_qwen_sub100_ind(run, study)
        complete.intersection_update(p for p,_,status in records if status in ("strict","repaired"))
        table = data.pivot(index=["variable_name","pid_norm"],columns="respondent_type",values="value_num")
        tables.append(table.rename(columns={"human":"human_"+name,"twin":name}))
    paired = pd.concat(tables, axis=1)
    # Resample people within assignment arms once per study so outcomes remain paired.
    rng = np.random.default_rng(42)
    pids = sorted(complete)
    positions = {p:i for i,p in enumerate(pids)}
    counts = np.zeros((2000,len(pids)),dtype=int)
    arms = np.array([cohort["pid_arms"][p] for p in pids])
    for arm in np.unique(arms):
        idx = np.flatnonzero(arms == arm)
        counts[:,idx] = rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),size=len(counts))
    study_draws = {name:[] for name in runs}
    for dv in scales[scales.study == study].itertuples():
        if dv.DV_variable in EXCLUDED_OUTCOMES:
            continue
        values = paired.loc[dv.DV_variable].dropna()
        values = values[values.index.isin(complete)]
        human = values["human_Base"]
        groups = [outcome_arm_for_pid(study,dv.DV_variable,p,cohort["pid_arms"]) for p in values.index]
        h = human - human.groupby(groups).transform("mean")
        for name in runs:
            assert np.array_equal(human.to_numpy(),values["human_"+name].to_numpy()), (study, dv.DV_variable, name, (human-values["human_"+name]).abs().max())
            pred = values[name]
            t = pred - pred.groupby(groups).transform("mean")
            collapsed = np.allclose(t,0)
            corr = np.nan if collapsed or np.allclose(h,0) else h.corr(t)
            metrics = compute_vector_metrics_full(human,pred,dv.DV_variable,dv.dv_min,dv.dv_max)
            rows.append(dict(study=study,outcome=dv.DV_variable,model=name,within_r=corr,
                             collapsed=collapsed,within_sd_ratio=t.std()/h.std() if h.std() else np.nan,**metrics))
            # Recompute group means inside each bootstrap draw.
            weights = counts[:,[positions[p] for p in values.index]]
            cov = np.zeros(len(weights))
            hss = np.zeros(len(weights))
            tss = np.zeros(len(weights))
            for group in set(groups):
                idx = np.array(groups) == group
                w = weights[:,idx]
                n = w.sum(axis=1).clip(min=1)
                hv, tv = human.to_numpy()[idx], pred.to_numpy()[idx]
                def weighted(v):
                    return (w*v).sum(axis=1)
                hs, ts = weighted(hv), weighted(tv)
                cov += weighted(hv*tv)-hs*ts/n
                hss += weighted(hv*hv)-hs*hs/n
                tss += weighted(tv*tv)-ts*ts/n
            denom = np.sqrt(hss.clip(min=0)*tss.clip(min=0))
            cor = np.divide(cov,denom,out=np.full_like(cov,np.nan),where=denom>1e-8)
            study_draws[name].append((np.arctanh(np.clip(cor,-.9999,.9999)),weights.sum(axis=1)))
    def aggregate(draws):
        z,w = (np.stack(a) for a in zip(*draws))
        denom = np.where(np.isfinite(z),w,0).sum(axis=0)
        return np.tanh(np.divide(np.nansum(z*w,axis=0),denom,out=np.full(len(denom),np.nan),where=denom>0))
    for reference in ["Base","FT-64"]:
        diff = aggregate(study_draws["Answer-only"])-aggregate(study_draws[reference])
        lo,hi = np.nanpercentile(diff,[2.5,97.5])
        bootstrap_rows.append(dict(study=study,reference=reference,lower=lo,upper=hi,valid=np.isfinite(diff).sum()))
pd.DataFrame(bootstrap_rows).to_csv(out/"within_r_paired_intervals.csv",index=False)
pd.DataFrame(status_rows).value_counts(sort=False).rename("count").to_csv(out/"response_status.csv")
frame = pd.DataFrame(rows)
frame.to_csv(out/"outcomes.csv",index=False)
summary = []
for study, subset in [("Overall",frame),*frame.groupby("study")]:
    for model, g in subset.groupby("model",sort=False):
        summary.append(dict(study=study,model=model,outcomes=len(g),collapsed=g.collapsed.sum(),
                            within_r=fisher_z_average(g.within_r,g.paired_n),
                            within_sd_ratio=g.within_sd_ratio.mean(),accuracy=g.accuracy.mean(),
                            overall_r=fisher_z_average(g.pearson_r,g.paired_n)))
pd.DataFrame(summary).to_csv(out/"comparison.csv",index=False)
print(pd.DataFrame(summary).round(4).to_string(index=False))
