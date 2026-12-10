import json
from pathlib import Path

import numpy as np
import pandas as pd
from twin500_sd.constants import EXCLUDED_OUTCOMES
from twin500_sd.finetune_eval import _load_qwen_sub100_ind, outcome_arm_for_pid
from twin500_sd.report_fig17 import fisher_z_average, load_dv_summary, compute_vector_metrics_full

out = Path(__file__).resolve().parent
manifest = json.loads((out.parent/"2026-12-07-finetune/split_manifest.json").read_text())
rows = []
for study, cohort in manifest["eval_studies"].items():
    columns = {}
    for loss, suffix in [("FT",""),("answer-only","-answer-only")]:
        for tag in ["t0-nothink-cap24576","t07-s42","t07-s43","t07-s44"]:
            df,_ = _load_qwen_sub100_ind(f"qwen35-9b-ft64{suffix}-{tag}",study)
            wide = df.pivot(index=["variable_name","pid_norm"],columns="respondent_type",values="value_num")
            columns["human"] = wide.human if "human" not in columns else columns["human"].combine_first(wide.human)
            columns[(loss,tag)] = wide.twin
    data = pd.DataFrame(columns).dropna()
    for dv in load_dv_summary().query("study == @study").itertuples():
        if dv.DV_variable in EXCLUDED_OUTCOMES:
            continue
        g = data.loc[dv.DV_variable]
        h = g["human"]
        arms = [outcome_arm_for_pid(study,dv.DV_variable,p,cohort["pid_arms"]) for p in g.index]
        hr = h-h.groupby(arms).transform("mean")
        for loss in ["FT","answer-only"]:
            samples = g[[(loss,f"t07-s{s}") for s in [42,43,44]]]
            preds = [(str(s),samples.iloc[:,i]) for i,s in enumerate([42,43,44])]
            preds.extend([("mean3",samples.mean(axis=1)),("T0",g[(loss,"t0-nothink-cap24576")])])
            for label,pred in preds:
                residual = pred-pred.groupby(arms).transform("mean")
                metrics = compute_vector_metrics_full(h,pred,dv.DV_variable,dv.dv_min,dv.dv_max)
                rows.append(dict(study=study,outcome=dv.DV_variable,loss=loss,draw=label,n=len(h),
                    r=hr.corr(residual) if residual.std()>1e-12 and hr.std()>1e-12 else np.nan,
                    sd_ratio=residual.std()/hr.std(),accuracy=metrics["accuracy"],
                    person_repeat_sd=samples.std(axis=1).mean() if label=="mean3" else np.nan))
df=pd.DataFrame(rows)
df.to_csv(out/"outcomes.csv",index=False)
result=[]
for study,sub in [("Overall",df),*df.groupby("study")]:
    for (loss,draw),g in sub.groupby(["loss","draw"]):
        result.append(dict(study=study,loss=loss,draw=draw,r=fisher_z_average(g.r,g.n),
                           sd_ratio=g.sd_ratio.mean(),accuracy=g.accuracy.mean(),
                           person_repeat_sd=g.person_repeat_sd.mean(),undefined_r=g.r.isna().sum()))
pd.DataFrame(result).to_csv(out/"comparison.csv",index=False)
