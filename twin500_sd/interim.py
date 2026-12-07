"""Compare a frozen, partially completed run on identical person/outcome pairs."""
import argparse
import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .constants import EXCLUDED_OUTCOMES, PUBLISHED_BASELINE_SPECS, RUNS_DIR, STUDIES, UPSTREAM_DIR
from .metrics import load_individual_level_csv, resolve_spec_dir
from .report_fig17 import (
    ACCURACY_EXCLUDED_OUTCOMES, compute_vector_metrics_full, fisher_z_average,
    load_dv_summary, summarize_distribution,
)

QWEN = "Qwen3.5-9B"
RANDOM = "Random benchmark"


def pairs(frame):
    return frame.pivot(index=["variable_name", "pid_norm"], columns="respondent_type",
                       values="value_num").reindex(columns=["human", "twin"])


def random_pairs(frame, study_ranges):
    rng = np.random.RandomState(42)
    humans = frame[frame.respondent_type == "human"]
    samples = []
    for outcome in frame.variable_name.unique():
        if outcome in EXCLUDED_OUTCOMES:
            continue
        values = humans.loc[humans.variable_name == outcome, ["pid_norm", "value_num"]].dropna().copy()
        if len(values) < 2:
            continue
        lo, hi = study_ranges.loc[outcome, ["dv_min", "dv_max"]]
        if outcome in ACCURACY_EXCLUDED_OUTCOMES or not np.isfinite(hi-lo) or hi <= lo:
            lo, hi = values.value_num.min(), values.value_num.max()
        values["twin"] = rng.uniform(lo, hi, len(values))
        values["variable_name"] = outcome
        samples.append(values.rename(columns={"value_num": "human"}))
    return pd.concat(samples).set_index(["variable_name", "pid_norm"])


def summary(group):
    return dict(n_sd=group.sd_ratio.count(), sd_ratio=group.sd_ratio.mean(),
                sd_ratio_median=group.sd_ratio.median(), accuracy=group.accuracy.mean(),
                n_accuracy=group.accuracy.count(), n_r=group.pearson_r.count(),
                pearson_r=fisher_z_average(group.pearson_r, group.paired_n),
                glass_delta_abs=group.glass_delta_abs.mean())


def chart(metrics, model_summary, out):
    matched = model_summary[model_summary.scope == "common_pairs"].sort_values("sd_ratio")
    q = metrics[(metrics.model == QWEN) & (metrics.scope == "available")].sd_ratio.dropna()
    fig, (ax, hist) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    ax.barh(matched.model, matched.sd_ratio,
            color=["#b44d23" if m == QWEN else "#4b768b" for m in matched.model])
    ax.axvline(1, color="black", ls="--", lw=1)
    ax.set(title="Same participants within each outcome", xlabel="Mean outcome SD ratio")
    hist.hist(q, bins=np.histogram_bin_edges(q, bins="auto"), color="#b44d23")
    hist.axvline(1, color="black", ls="--", lw=1)
    hist.set(title=f"Qwen on all available pairs ({len(q)} outcomes)", xlabel="Qwen SD / human SD", ylabel="Outcome count")
    fig.suptitle("Full Persona  ·  interim snapshot", fontsize=15)
    fig.savefig(out / "sd_comparison.png", dpi=160)
    plt.close(fig)


def generate(run, out):
    out.mkdir(parents=True, exist_ok=True)
    dv = load_dv_summary()
    rows, coverage, checks = [], [], []
    for study in STUDIES:
        folder = RUNS_DIR / run / study
        sc = json.loads((folder / "score_summary.json").read_text())
        meta = json.loads((folder / "run_meta.json").read_text())
        with sqlite3.connect((folder / "records.sqlite").as_uri() + "?mode=ro", uri=True) as conn:
            successful = {r[0] for r in conn.execute("select pid from responses where status in ('strict','repaired')")}
            tokens = conn.execute("select min(prompt_tokens), max(prompt_tokens), sum(completion_tokens), sum(reasoning_tokens) from responses").fetchone()
        coverage.append(dict(study=study, expected=sc["expected_n"], completed=len(successful),
                             strict=sc["status_counts"].get("strict", 0), repaired=sc["status_counts"].get("repaired", 0),
                             prompt_min=tokens[0], prompt_max=tokens[1], completion_tokens=tokens[2],
                             reasoning_tokens=tokens[3], context=meta["server_max_model_len"]))
        ranges = dv[dv.study == study].set_index("DV_variable")
        qp = pairs(load_individual_level_csv(folder / "eval/meta analysis individual level.csv"))
        qp = qp[qp.index.get_level_values("pid_norm").isin(successful)]
        models = {QWEN: qp}
        for spec in PUBLISHED_BASELINE_SPECS:
            root = resolve_spec_dir(UPSTREAM_DIR / "results" / study, spec["spec_prefixes"])
            frame = load_individual_level_csv(root / "meta analysis individual level.csv.gz")
            models[spec["label"]] = pairs(frame)
            if spec == PUBLISHED_BASELINE_SPECS[0]:
                models[RANDOM] = random_pairs(frame, ranges)
        for outcome, scale in ranges.iterrows():
            if outcome in EXCLUDED_OUTCOMES:
                continue
            available = {}
            for model, frame in models.items():
                frame = frame[frame.index.get_level_values("variable_name") == outcome].droplevel("variable_name")
                available[model] = frame.replace([np.inf, -np.inf], np.nan).dropna()
            shared = available[QWEN].index
            for frame in available.values():
                shared = shared.intersection(frame.index)
            human = available[QWEN].loc[shared, "human"]
            for model, frame in available.items():
                matched = frame.loc[shared]
                diff = (human - matched.human).abs()
                checks.append(dict(study=study, outcome=outcome, model=model, common_n=len(shared),
                                   human_value_disagreements=int((diff > 1e-6).sum()),
                                   max_human_difference=diff.max()))
                for scope, group in [("available", frame), ("common_pairs", matched)]:
                    stats = compute_vector_metrics_full(group.human, group.twin, outcome, scale.dv_min, scale.dv_max)
                    rows.append(dict(scope=scope, model=model, study=study, outcome=outcome, **stats))
    metrics = pd.DataFrame(rows)
    metrics.loc[metrics.paired_n < 2, ["human_mean", "twin_mean"]] = np.nan
    metrics.to_csv(out / "model_outcomes.csv", index=False)
    pd.DataFrame(coverage).to_csv(out / "coverage.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "human_alignment.csv", index=False)
    summaries, distributions = [], []
    for (scope, model), group in metrics.groupby(["scope", "model"], sort=False):
        summaries.append(dict(scope=scope, model=model, **summary(group)))
        distributions.append(dict(scope=scope, **summarize_distribution(group, model)))
    model_summary = pd.DataFrame(summaries)
    model_summary.to_csv(out / "model_summary.csv", index=False)
    pd.DataFrame(distributions).to_csv(out / "distribution.csv", index=False)
    q = metrics[(metrics.model == QWEN) & (metrics.scope == "available")]
    pd.DataFrame([dict(study=study, **summary(group)) for study, group in q.groupby("study")]).to_csv(out / "qwen_studies.csv", index=False)
    tails = pd.concat([q.nsmallest(10, "sd_ratio").assign(tail="lowest"), q.nlargest(10, "sd_ratio").assign(tail="highest")])
    tails.to_csv(out / "extremes.csv", index=False)
    catalog = dv[["study", "DV_variable", "dv_min", "dv_max"]].rename(columns={"DV_variable": "outcome"})
    catalog = catalog.merge(q.drop(columns=["scope", "model"]), how="left", on=["study", "outcome"], validate="one_to_one")
    catalog["status"] = np.select(
        [catalog.outcome.isin(EXCLUDED_OUTCOMES), catalog.outcome.eq("scenario_open_QI") & catalog.sd_ratio.isna(),
         catalog.paired_n.lt(2), catalog.human_sd.eq(0)],
        ["upstream exclusion", "external judge unavailable", "insufficient pairs", "constant human vector"],
        default="scored")
    catalog.to_csv(out / "qwen_outcomes.csv", index=False)
    chart(metrics, model_summary, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    generate(args.run, args.out)
