"""Figure 17 cross-study aggregation, distribution analysis, and provenance reporting."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from .constants import (
    DEFAULT_VLLM_ENDPOINT,
    EXCLUDED_OUTCOMES,
    MEGA_STUDY_DATA_DIR,
    MEGA_STUDY_HF_COMMIT,
    MEGA_STUDY_HF_REPO,
    PERSONA_CHUNK_FILES,
    PERSONA_CHUNKS_DIR,
    PERSONA_HF_COMMIT,
    PERSONA_HF_REPO,
    PUBLISHED_BASELINE_SPECS,
    ROOT,
    RUNS_DIR,
    STUDIES,
    UPSTREAM_DIR,
    UPSTREAM_REPO_COMMIT,
)
from .metrics import load_individual_level_csv, resolve_spec_dir

DV_STUDY_TO_FOLDER: dict[str, str] = {
    "Accuracy Nudge": "accuracy_nudges",
    "Affective Primes": "affective_priming",
    "Consumer Minimalism": "consumer_minimalism",
    "Defaults": "default_eric",
    "Digital certificates for luxury consumption": "digital_certification",
    "Junk Fees": "junk_fees",
    "Obedient twins": "obedient_twins",
    "Preferences for redistribution": "preference_redistribution",
    "Privacy": "privacy",
    "Promiscuous donors": "promiscuous_donors",
    "Story Beliefs": "story_beliefs",
    "Targeting fairness": "targeting_fairness",
    "context effects": "context_effects",
    "hiring algorithms": "hiring_algorithms",
    "idea evaluation": "idea_evaluation",
    "idea generation": "idea_generation",
    "infotainment news sharing": "infotainment",
    "quantitative intuition": "quantitative_intuition",
    "recommendation systems": "recommendation_algorithms",
}
FOLDER_TO_DV_STUDY: dict[str, str] = {v: k for k, v in DV_STUDY_TO_FOLDER.items()}

ACCURACY_EXCLUDED_OUTCOMES = {"log_WTP", "DAT_perf", "SSPT"}

BASELINE_COL_KEYS: dict[str, str] = {
    "GPT-4.1": "gpt41_t07_sd_ratio",
    "GPT-4.1 (Fig. 18)": "gpt41_t0_sd_ratio",
    "DeepSeek-R1-0528": "deepseek_r1_sd_ratio",
    "Gemini 2.5 Flash": "gemini25_flash_sd_ratio",
    "Gemini 3 Pro": "gemini3_pro_sd_ratio",
    "GPT-5": "gpt5_sd_ratio",
    "Fine-tuned GPT-4.1": "ft_gpt41_sd_ratio",
}


def load_dv_summary() -> pd.DataFrame:
    """Load upstream dv_variables_summary.csv and join canonical folder names."""
    dv_path = UPSTREAM_DIR / "post_metric_calculation" / "dv_variables_summary.csv"
    df = pd.read_csv(dv_path)
    df["study"] = df["study_name"].map(DV_STUDY_TO_FOLDER)
    if df["study"].isna().any():
        bad = df[df["study"].isna()]["study_name"].unique().tolist()
        raise ValueError(f"Unmapped study names in dv_variables_summary.csv: {bad}")
    df["dv_min"] = pd.to_numeric(df["DV_min"], errors="coerce")
    df["dv_max"] = pd.to_numeric(df["DV_max"], errors="coerce")
    return df


def fisher_z_average(
    correlations: np.ndarray | list[float],
    weights: np.ndarray | list[float] | None = None,
) -> float:
    """Weighted Fisher z-transformed average correlation matching upstream compute_vector_metrics.py."""
    corr_arr = np.asarray(correlations, dtype=float)
    mask = ~np.isnan(corr_arr)
    clean = corr_arr[mask]
    if len(clean) == 0:
        return float("nan")
    clean = np.clip(clean, -0.9999, 0.9999)
    z_vals = np.arctanh(clean)

    if weights is not None:
        w_arr = np.asarray(weights, dtype=float)[mask]
        if len(w_arr) == len(z_vals) and np.all(np.isfinite(w_arr)) and np.sum(w_arr) > 0:
            avg_z = float(np.average(z_vals, weights=w_arr))
        else:
            avg_z = float(np.mean(z_vals))
    else:
        avg_z = float(np.mean(z_vals))
    return float(np.tanh(avg_z))


def compute_vector_metrics_full(
    human_vals: np.ndarray | pd.Series | list[float],
    twin_vals: np.ndarray | pd.Series | list[float],
    outcome: str | None = None,
    dv_min: float | None = None,
    dv_max: float | None = None,
) -> dict[str, float | int]:
    """Compute paired SD ratio, Pearson r, MAE, normalized accuracy, and |Glass's delta|."""
    h_arr = pd.to_numeric(pd.Series(human_vals), errors="coerce").to_numpy(dtype=float)
    t_arr = pd.to_numeric(pd.Series(twin_vals), errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(h_arr) & np.isfinite(t_arr)
    h = h_arr[mask]
    t = t_arr[mask]
    n = int(len(h))

    if n < 2:
        return {
            "paired_n": n,
            "human_mean": float(np.mean(h)) if n == 1 else float("nan"),
            "twin_mean": float(np.mean(t)) if n == 1 else float("nan"),
            "human_sd": float("nan"),
            "twin_sd": float("nan"),
            "sd_ratio": float("nan"),
            "pearson_r": float("nan"),
            "mae": float("nan"),
            "accuracy": float("nan"),
            "glass_delta_abs": float("nan"),
        }

    h_mean = float(np.mean(h))
    t_mean = float(np.mean(t))
    h_sd = float(np.std(h, ddof=0))
    t_sd = float(np.std(t, ddof=0))
    mae = float(np.mean(np.abs(h - t)))

    if h_sd == 0.0:
        sd_ratio = float("nan")
        r = 0.0
        glass_delta_abs = float("nan")
    elif t_sd == 0.0:
        sd_ratio = 0.0
        r = 0.0
        glass_delta_abs = float(abs((t_mean - h_mean) / h_sd))
    else:
        sd_ratio = float(t_sd / h_sd)
        r = float(pearsonr(h, t)[0])
        glass_delta_abs = float(abs((t_mean - h_mean) / h_sd))

    if (
        outcome in ACCURACY_EXCLUDED_OUTCOMES
        or dv_min is None
        or dv_max is None
        or np.isnan(dv_min)
        or np.isnan(dv_max)
        or dv_max <= dv_min
    ):
        accuracy = float("nan")
    else:
        accuracy = float(1.0 - mae / (dv_max - dv_min))

    return {
        "paired_n": n,
        "human_mean": h_mean,
        "twin_mean": t_mean,
        "human_sd": h_sd,
        "twin_sd": t_sd,
        "sd_ratio": sd_ratio,
        "pearson_r": r,
        "mae": mae,
        "accuracy": accuracy,
        "glass_delta_abs": glass_delta_abs,
    }


def score_individual_level_full(
    df: pd.DataFrame,
    dv_lookup: dict[tuple[str, str], tuple[float, float]],
    study_name: str,
    valid_pids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Score all outcomes in an individual-level human+twin DataFrame."""
    work = df[df["pid_norm"].isin(valid_pids)] if valid_pids is not None else df
    humans = work[work["respondent_type"] == "human"]
    twins = work[work["respondent_type"] == "twin"]
    outcomes = list(dict.fromkeys(humans["variable_name"].tolist()))

    rows: list[dict[str, Any]] = []
    for var in outcomes:
        if var in EXCLUDED_OUTCOMES:
            continue
        h_sub = humans[humans["variable_name"] == var][["pid_norm", "value_num"]].rename(columns={"value_num": "h"})
        t_sub = twins[twins["variable_name"] == var][["pid_norm", "value_num"]].rename(columns={"value_num": "t"})
        merged = pd.merge(h_sub, t_sub, on="pid_norm", how="inner")
        dv_min, dv_max = dv_lookup.get((study_name, var), (float("nan"), float("nan")))
        stats = compute_vector_metrics_full(
            merged["h"],
            merged["t"],
            outcome=var,
            dv_min=dv_min,
            dv_max=dv_max,
        )
        rows.append({"study": study_name, "outcome": var, "dv_min": dv_min, "dv_max": dv_max, **stats})
    return rows


def compute_random_benchmark_rows(
    dv_lookup: dict[tuple[str, str], tuple[float, float]],
) -> pd.DataFrame:
    """Reproduce upstream compute_vector_metrics.py random_benchmark (np.random.seed(42) per study)."""
    results: list[dict[str, Any]] = []
    results_root = UPSTREAM_DIR / "results"
    for study in STUDIES:
        study_dir = results_root / study
        # Prefer a baseline CSV that includes all DVs (e.g., deepseek_ or GPT5_)
        csv_path: Path | None = None
        for spec in PUBLISHED_BASELINE_SPECS:
            if spec["label"] == "Gemini 3 Pro":
                continue
            sd = resolve_spec_dir(study_dir, spec["spec_prefixes"])
            if sd and (sd / "meta analysis individual level.csv.gz").is_file():
                csv_path = sd / "meta analysis individual level.csv.gz"
                break
        if csv_path is None:
            continue

        df = load_individual_level_csv(csv_path)
        np.random.seed(42)
        variables = [v for v in df["variable_name"].unique() if v not in EXCLUDED_OUTCOMES]
        for var in variables:
            human_vals = (
                df[(df["variable_name"] == var) & (df["respondent_type"] == "human")]["value_num"]
                .dropna()
                .to_numpy(dtype=float)
            )
            if len(human_vals) < 2:
                continue
            dv_min, dv_max = dv_lookup.get((study, var), (float("nan"), float("nan")))
            if var in ACCURACY_EXCLUDED_OUTCOMES or np.isnan(dv_min) or np.isnan(dv_max) or dv_max <= dv_min:
                rand_vals = np.random.uniform(np.min(human_vals), np.max(human_vals), size=len(human_vals))
            else:
                rand_vals = np.random.uniform(dv_min, dv_max, size=len(human_vals))
            stats = compute_vector_metrics_full(
                human_vals,
                rand_vals,
                outcome=var,
                dv_min=dv_min,
                dv_max=dv_max,
            )
            results.append({"model": "Random benchmark", "study": study, "outcome": var, **stats})
    return pd.DataFrame(results)


def summarize_distribution(df_model: pd.DataFrame, model_label: str) -> dict[str, Any]:
    """Compute SD ratio distribution statistics and compression/amplification rates."""
    vals = df_model["sd_ratio"].dropna().to_numpy(dtype=float)
    n = int(len(vals))
    if n == 0:
        return {"model": model_label, "n_outcomes": 0}
    n_lt_1 = int(np.sum(vals < 1.0))
    n_lt_0_5 = int(np.sum(vals < 0.5))
    n_eq_0 = int(np.sum(vals == 0.0))
    n_mid = int(np.sum((vals >= 0.8) & (vals <= 1.2)))
    n_gt_1 = int(np.sum(vals > 1.0))
    n_gt_1_2 = int(np.sum(vals > 1.2))
    n_gt_1_5 = int(np.sum(vals > 1.5))
    return {
        "model": model_label,
        "n_outcomes": n,
        "min": float(np.min(vals)),
        "q10": float(np.quantile(vals, 0.10)),
        "q25": float(np.quantile(vals, 0.25)),
        "median": float(np.quantile(vals, 0.50)),
        "q75": float(np.quantile(vals, 0.75)),
        "q90": float(np.quantile(vals, 0.90)),
        "max": float(np.max(vals)),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)),
        "n_lt_1": n_lt_1,
        "pct_lt_1": 100.0 * n_lt_1 / n,
        "n_lt_0_5": n_lt_0_5,
        "pct_lt_0_5": 100.0 * n_lt_0_5 / n,
        "n_eq_0": n_eq_0,
        "pct_eq_0": 100.0 * n_eq_0 / n,
        "n_0_8_to_1_2": n_mid,
        "pct_0_8_to_1_2": 100.0 * n_mid / n,
        "n_gt_1": n_gt_1,
        "pct_gt_1": 100.0 * n_gt_1 / n,
        "n_gt_1_2": n_gt_1_2,
        "pct_gt_1_2": 100.0 * n_gt_1_2 / n,
        "n_gt_1_5": n_gt_1_5,
        "pct_gt_1_5": 100.0 * n_gt_1_5 / n,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _git_info() -> dict[str, str]:
    info: dict[str, str] = {}
    for key, cmd in [
        ("branch", ["git", "-c", "safe.directory=*", "rev-parse", "--abbrev-ref", "HEAD"]),
        ("head_commit", ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"]),
    ]:
        try:
            res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
            info[key] = res.stdout.strip()
        except Exception:
            info[key] = "unknown"
    return info


def _summarize_model_row(
    df_model: pd.DataFrame,
    model: str,
    figure: str,
    temperature: str | float,
    common_keys: set[tuple[str, str]],
) -> dict[str, Any]:
    valid_sd = df_model.dropna(subset=["sd_ratio"])
    valid_acc = df_model.dropna(subset=["accuracy"])
    valid_r = df_model.dropna(subset=["pearson_r"])
    valid_g = df_model.dropna(subset=["glass_delta_abs"])

    common_sub = valid_sd[
        valid_sd.apply(lambda r: (str(r["study"]), str(r["outcome"])) in common_keys, axis=1)
    ]
    study_means = valid_sd.groupby("study")["sd_ratio"].mean()
    return {
        "model": model,
        "figure": figure,
        "temperature": temperature,
        "n_outcomes": int(len(valid_sd)),
        "sd_ratio_mean": float(valid_sd["sd_ratio"].mean()) if len(valid_sd) else float("nan"),
        "sd_ratio_std": float(valid_sd["sd_ratio"].std(ddof=1)) if len(valid_sd) > 1 else float("nan"),
        "sd_ratio_median": float(valid_sd["sd_ratio"].median()) if len(valid_sd) else float("nan"),
        "sd_ratio_mean_common162": float(common_sub["sd_ratio"].mean()) if len(common_sub) else float("nan"),
        "fisher_z_r_weighted": fisher_z_average(valid_r["pearson_r"].to_numpy(), valid_r["paired_n"].to_numpy()),
        "r_mean_unweighted": float(valid_r["pearson_r"].mean()) if len(valid_r) else float("nan"),
        "accuracy_mean": float(valid_acc["accuracy"].mean()) if len(valid_acc) else float("nan"),
        "accuracy_n": int(len(valid_acc)),
        "mae_mean": float(valid_sd["mae"].mean()) if len(valid_sd) else float("nan"),
        "glass_delta_abs_mean": float(valid_g["glass_delta_abs"].mean()) if len(valid_g) else float("nan"),
        "study_macro_sd_ratio": float(study_means.mean()) if len(study_means) else float("nan"),
    }


def generate_fig17_reports(run_name: str, out_dir: Path | None = None) -> dict[str, Any]:
    """Generate Figure 17 comparison CSVs, distributions, extremes, and metadata."""
    target_dir = out_dir or (Path(__file__).resolve().parent / "results")
    target_dir.mkdir(parents=True, exist_ok=True)

    dv_df = load_dv_summary()
    dv_lookup: dict[tuple[str, str], tuple[float, float]] = {
        (str(r["study"]), str(r["DV_variable"])): (float(r["dv_min"]), float(r["dv_max"]))
        for _, r in dv_df.iterrows()
    }

    # 1. Load Qwen3.5-9B individual-level scored outputs and run SQLite telemetry
    qwen_rows: list[dict[str, Any]] = []
    study_telemetry: dict[str, dict[str, Any]] = {}
    matched_pids_by_study: dict[str, set[str] | None] = {}
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_reasoning_tokens = 0
    total_elapsed_sec = 0.0
    run_meta_sample: dict[str, Any] = {}

    for study in STUDIES:
        run_study_dir = RUNS_DIR / run_name / study
        eval_ind_csv = run_study_dir / "eval" / "meta analysis individual level.csv"
        score_json = run_study_dir / "score_summary.json"
        db_path = run_study_dir / "records.sqlite"
        meta_path = run_study_dir / "run_meta.json"

        if meta_path.is_file() and not run_meta_sample:
            run_meta_sample = json.loads(meta_path.read_text(encoding="utf-8"))

        status_counts: dict[str, int] = {}
        expected_n = 0
        succeeded_n = 0
        if score_json.is_file():
            sc = json.loads(score_json.read_text(encoding="utf-8"))
            expected_n = int(sc.get("expected_n", 0))
            succeeded_n = int(sc.get("succeeded_n", 0))
            status_counts = dict(sc.get("status_counts", {}))

        tok_stats = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "elapsed_sec": 0.0,
        }
        valid_pids_here: set[str] | None = None
        if db_path.is_file():
            conn = sqlite3.connect(str(db_path))
            try:
                agg = conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(prompt_tokens), 0),
                        COALESCE(SUM(completion_tokens), 0),
                        COALESCE(SUM(reasoning_tokens), 0),
                        COALESCE(SUM(elapsed_sec), 0.0)
                    FROM responses
                    """
                ).fetchone()
                tok_stats = {
                    "prompt_tokens": int(agg[0]),
                    "completion_tokens": int(agg[1]),
                    "reasoning_tokens": int(agg[2]),
                    "elapsed_sec": float(agg[3]),
                }
                if succeeded_n < expected_n:
                    rows_p = conn.execute(
                        "SELECT pid FROM responses WHERE status IN ('strict', 'repaired')"
                    ).fetchall()
                    valid_pids_here = {str(r[0]) for r in rows_p}
            finally:
                conn.close()

        matched_pids_by_study[study] = valid_pids_here
        total_prompt_tokens += tok_stats["prompt_tokens"]
        total_completion_tokens += tok_stats["completion_tokens"]
        total_reasoning_tokens += tok_stats["reasoning_tokens"]
        total_elapsed_sec += tok_stats["elapsed_sec"]

        study_telemetry[study] = {
            "expected_n": expected_n,
            "succeeded_n": succeeded_n,
            "strict_n": int(status_counts.get("strict", 0)),
            "repaired_n": int(status_counts.get("repaired", 0)),
            "parse_error_n": int(status_counts.get("parse_error", 0)),
            "truncated_n": int(status_counts.get("truncated", 0)),
            "error_n": int(status_counts.get("error", 0)),
            "missing_n": int(status_counts.get("missing", 0)),
            **tok_stats,
        }

        if eval_ind_csv.is_file():
            ind_df = load_individual_level_csv(eval_ind_csv)
            for row in score_individual_level_full(ind_df, dv_lookup=dv_lookup, study_name=study):
                qwen_rows.append({"model": "Qwen3.5-9B", **row})

    qwen_df = pd.DataFrame(qwen_rows)
    qwen_by_key = {(str(r["study"]), str(r["outcome"])): r for _, r in qwen_df.iterrows()}

    # 2. Compute all 7 published baselines across all outcomes
    baseline_dfs: dict[str, pd.DataFrame] = {}
    matched_baseline_dfs: dict[str, pd.DataFrame] = {}
    any_partial = any(v is not None for v in matched_pids_by_study.values())

    for spec in PUBLISHED_BASELINE_SPECS:
        label = spec["label"]
        b_rows: list[dict[str, Any]] = []
        mb_rows: list[dict[str, Any]] = []
        for study in STUDIES:
            sd = resolve_spec_dir(UPSTREAM_DIR / "results" / study, spec["spec_prefixes"])
            if sd is None:
                continue
            csv_path = sd / "meta analysis individual level.csv.gz"
            if not csv_path.is_file():
                continue
            bdf = load_individual_level_csv(csv_path)
            for r in score_individual_level_full(bdf, dv_lookup=dv_lookup, study_name=study):
                b_rows.append({"model": label, **r})
            if any_partial:
                vp = matched_pids_by_study.get(study)
                for r in score_individual_level_full(bdf, dv_lookup=dv_lookup, study_name=study, valid_pids=vp):
                    mb_rows.append({"model": label, **r})
        baseline_dfs[label] = pd.DataFrame(b_rows)
        if any_partial:
            matched_baseline_dfs[label] = pd.DataFrame(mb_rows)

    random_df = compute_random_benchmark_rows(dv_lookup=dv_lookup)

    # 3. Build 164-outcome full table
    full_records: list[dict[str, Any]] = []
    for _, dvr in dv_df.iterrows():
        study = str(dvr["study"])
        outcome = str(dvr["DV_variable"])
        tel = study_telemetry.get(study, {})
        qr = qwen_by_key.get((study, outcome))

        if outcome in EXCLUDED_OUTCOMES:
            eval_status = "excluded_creativity_rating_byhuman"
        elif qr is None or np.isnan(qr["sd_ratio"]):
            eval_status = "unpaired_missing_openai_key" if outcome == "scenario_open_QI" else "unpaired"
        else:
            eval_status = "included"

        rec: dict[str, Any] = {
            "study": study,
            "outcome": outcome,
            "dv_min": float(dvr["dv_min"]) if pd.notna(dvr["dv_min"]) else float("nan"),
            "dv_max": float(dvr["dv_max"]) if pd.notna(dvr["dv_max"]) else float("nan"),
            "eval_status": eval_status,
            "expected_n": tel.get("expected_n", 0),
            "succeeded_n": tel.get("succeeded_n", 0),
            "strict_n": tel.get("strict_n", 0),
            "repaired_n": tel.get("repaired_n", 0),
            "parse_error_n": tel.get("parse_error_n", 0),
            "truncated_n": tel.get("truncated_n", 0),
            "error_n": tel.get("error_n", 0),
            "missing_n": tel.get("missing_n", 0),
            "paired_n": int(qr["paired_n"]) if qr is not None else 0,
            "human_mean": float(qr["human_mean"]) if qr is not None else float("nan"),
            "qwen_mean": float(qr["twin_mean"]) if qr is not None else float("nan"),
            "human_sd": float(qr["human_sd"]) if qr is not None else float("nan"),
            "qwen_sd": float(qr["twin_sd"]) if qr is not None else float("nan"),
            "sd_ratio": float(qr["sd_ratio"]) if qr is not None else float("nan"),
            "pearson_r": float(qr["pearson_r"]) if qr is not None else float("nan"),
            "mae": float(qr["mae"]) if qr is not None else float("nan"),
            "accuracy": float(qr["accuracy"]) if qr is not None else float("nan"),
            "glass_delta_abs": float(qr["glass_delta_abs"]) if qr is not None else float("nan"),
        }
        for spec in PUBLISHED_BASELINE_SPECS:
            label = spec["label"]
            col_key = BASELINE_COL_KEYS[label]
            bdf = baseline_dfs[label]
            hit = bdf[(bdf["study"] == study) & (bdf["outcome"] == outcome)]
            rec[col_key] = float(hit["sd_ratio"].iloc[0]) if len(hit) else float("nan")
            if any_partial:
                mbdf = matched_baseline_dfs[label]
                mhit = mbdf[(mbdf["study"] == study) & (mbdf["outcome"] == outcome)]
                rec[f"matched_{col_key}"] = float(mhit["sd_ratio"].iloc[0]) if len(mhit) else float("nan")
        full_records.append(rec)

    full_df = pd.DataFrame(full_records)
    full_csv = target_dir / "qwen35_9b_outcomes_full.csv"
    full_df.to_csv(full_csv, index=False)

    # 4. Figure 17 model summary table
    common_keys = set(
        zip(
            qwen_df.dropna(subset=["sd_ratio"])["study"].astype(str),
            qwen_df.dropna(subset=["sd_ratio"])["outcome"].astype(str),
        )
    )
    for bdf in baseline_dfs.values():
        valid_b = bdf.dropna(subset=["sd_ratio"])
        common_keys &= set(zip(valid_b["study"].astype(str), valid_b["outcome"].astype(str)))

    summary_rows: list[dict[str, Any]] = [
        _summarize_model_row(
            qwen_df,
            model="Qwen3.5-9B (T=0, no-thinking)",
            figure="Local",
            temperature=0.0,
            common_keys=common_keys,
        )
    ]
    dist_rows: list[dict[str, Any]] = [summarize_distribution(qwen_df, "Qwen3.5-9B (T=0, no-thinking)")]

    for spec in PUBLISHED_BASELINE_SPECS:
        label = spec["label"]
        bdf = baseline_dfs[label]
        summary_rows.append(
            _summarize_model_row(
                bdf,
                model=label,
                figure=spec["figure"],
                temperature=spec["temperature"],
                common_keys=common_keys,
            )
        )
        dist_rows.append(summarize_distribution(bdf, label))

    summary_rows.append(
        _summarize_model_row(
            random_df,
            model="Random benchmark",
            figure="17",
            temperature="N/A",
            common_keys=common_keys,
        )
    )
    dist_rows.append(summarize_distribution(random_df, "Random benchmark"))

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = target_dir / "figure17_model_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    dist_df = pd.DataFrame(dist_rows)
    dist_csv = target_dir / "sd_ratio_distribution_by_model.csv"
    dist_df.to_csv(dist_csv, index=False)

    # 5. Extreme outcomes (Top-10 lowest and Top-10 highest SD ratios for Qwen3.5-9B)
    valid_full = full_df[full_df["sd_ratio"].notna()].copy()
    low10 = valid_full.sort_values(["sd_ratio", "study", "outcome"], ascending=[True, True, True]).head(10).copy()
    low10.insert(0, "rank_group", "lowest_10")
    low10.insert(1, "rank", range(1, len(low10) + 1))

    high10 = valid_full.sort_values(["sd_ratio", "study", "outcome"], ascending=[False, True, True]).head(10).copy()
    high10.insert(0, "rank_group", "highest_10")
    high10.insert(1, "rank", range(1, len(high10) + 1))

    extremes_df = pd.concat([low10, high10], ignore_index=True)
    extremes_csv = target_dir / "qwen35_9b_extreme_outcomes.csv"
    extremes_df.to_csv(extremes_csv, index=False)

    # 6. Non-secret metadata provenance JSON
    persona_hashes = {
        fname: _sha256_file(PERSONA_CHUNKS_DIR / Path(fname).name)
        for fname in PERSONA_CHUNK_FILES
        if (PERSONA_CHUNKS_DIR / Path(fname).name).is_file()
    }
    study_hashes = {
        study: _sha256_file(MEGA_STUDY_DATA_DIR / f"{study}-00000-of-00001.parquet")
        for study in STUDIES
        if (MEGA_STUDY_DATA_DIR / f"{study}-00000-of-00001.parquet").is_file()
    }

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "git": _git_info(),
        "upstream": {
            "repo": "https://github.com/TianyiPeng/Twin-2K-500-Mega-Study",
            "commit": UPSTREAM_REPO_COMMIT,
            "local_vllm_bridge": True,
        },
        "datasets": {
            "persona_repo": PERSONA_HF_REPO,
            "persona_commit": PERSONA_HF_COMMIT,
            "persona_chunk_sha256": persona_hashes,
            "mega_study_repo": MEGA_STUDY_HF_REPO,
            "mega_study_commit": MEGA_STUDY_HF_COMMIT,
            "study_parquet_sha256": study_hashes,
        },
        "inference_settings": {
            "endpoint": run_meta_sample.get("endpoint", DEFAULT_VLLM_ENDPOINT),
            "served_model": run_meta_sample.get("served_model", "qwen3.5-9b"),
            "server_max_model_len": run_meta_sample.get("server_max_model_len", 65536),
            "temperature": run_meta_sample.get("temperature", 0.0),
            "requested_max_tokens": run_meta_sample.get("requested_max_tokens", 16384),
            "enable_thinking": run_meta_sample.get("enable_thinking", False),
            "include_reasoning": run_meta_sample.get("include_reasoning", False),
            "seed": 42,
        },
        "telemetry": {
            "total_expected_surveys": sum(t["expected_n"] for t in study_telemetry.values()),
            "total_succeeded_surveys": sum(t["succeeded_n"] for t in study_telemetry.values()),
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_reasoning_tokens": total_reasoning_tokens,
            "total_request_elapsed_sec": total_elapsed_sec,
            "common_outcomes_count": len(common_keys),
            "per_study": study_telemetry,
        },
        "rerun_commands": {
            "fetch": "python -m twin500_sd fetch --all-studies",
            "preflight": "python -m twin500_sd preflight --all-studies --golden-check",
            "run": f"python -m twin500_sd run --run {run_name} --all-studies --concurrency 3",
            "score": f"python -m twin500_sd score --run {run_name} --all-studies",
            "report": f"python -m twin500_sd report --run {run_name}",
        },
    }
    meta_json_path = target_dir / "experiment_metadata.json"
    meta_json_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "full_csv": str(full_csv),
        "summary_csv": str(summary_csv),
        "distribution_csv": str(dist_csv),
        "extremes_csv": str(extremes_csv),
        "metadata_json": str(meta_json_path),
        "summary": summary_df.to_dict(orient="records"),
        "distribution": dist_df.to_dict(orient="records"),
    }
