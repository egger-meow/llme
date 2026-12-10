"""Evaluation, official mega_study_evaluation runner, golden check, and baseline comparison."""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .constants import (
    LABELS_STUDIES,
    MEGA_STUDY_DATA_DIR,
    PUBLISHED_BASELINE_SPECS,
    REF_DIR,
    RUNS_DIR,
    UPSTREAM_DIR,
    normalize_pid,
)
from .metrics import (
    load_individual_level_csv,
    resolve_spec_dir,
    score_individual_level_df,
)
from .parse_and_impute import (
    export_survey_jsons_to_eval_csv,
    find_reference_csv_template,
    impute_survey_json,
)
from .runner import SUCCESS_STATUSES


def _filter_strict_twin_csv(study: str, twin_csv: Path) -> list[str]:
    """Drop incomplete rows only for studies whose official evaluator asserts fixed non-NaN item counts."""
    if study not in ("junk_fees", "idea_evaluation", "privacy"):
        return []

    with twin_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) <= 3:
        return []

    headers = rows[0]
    twin_idx = headers.index("TWIN_ID")
    kept = [rows[0], rows[1], rows[2]]
    dropped: list[str] = []

    if study == "junk_fees":
        categories = ["Hotel", "Car", "Ticket", "Food", "Apart", "Health", "CC"]
        mcq_idxs = [next(i for i, h in enumerate(headers) if h.startswith(f"{c}.MCQ")) for c in categories]
        fair_idxs = [next(i for i, h in enumerate(headers) if h.startswith(f"{c}.Fair")) for c in categories]
        for row in rows[3:]:
            n_mcq = sum(1 for i in mcq_idxs if i < len(row) and row[i].strip() != "")
            n_fair = sum(1 for i in fair_idxs if i < len(row) and row[i].strip() != "")
            if n_mcq == 6 and n_fair == 6:
                kept.append(row)
            else:
                dropped.append(row[twin_idx])
    elif study == "idea_evaluation":
        rating_cols = set()
        for prefix, rng in [("_Q11", range(1, 201)), ("_Q23", range(1, 201)), ("_Q13", range(1, 201)), ("_Q24", range(1, 201)), ("_Q14", range(1, 201)), ("_Q25", range(1, 201))]:
            for idx in rng:
                rating_cols.add(f"{idx}{prefix}")
        r_idxs = [i for i, h in enumerate(headers) if h in rating_cols]
        for row in rows[3:]:
            n_rat = sum(1 for i in r_idxs if i < len(row) and row[i].strip() != "")
            if n_rat == 20:
                kept.append(row)
            else:
                dropped.append(row[twin_idx])
    elif study == "privacy":
        ppv_names = {"Q11_1", "Q138_1", "Q140_1", "Q142_1", "Q2_1", "Q2_1.1"}
        ppv_idxs = [i for i, h in enumerate(headers) if h in ppv_names]
        for row in rows[3:]:
            ppv = [row[i] for i in ppv_idxs if i < len(row) and row[i].strip()]
            if len(ppv) == 1 and pd.to_numeric(pd.Series(ppv), errors="coerce").notna().all():
                kept.append(row)
            else:
                dropped.append(row[twin_idx])

    if dropped:
        with twin_csv.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(kept)
    return dropped


def run_official_mega_eval(
    study: str,
    human_csv: Path,
    twin_csv: Path,
    eval_out_dir: Path,
) -> tuple[Path, Path]:
    script = UPSTREAM_DIR / "mega_study_evaluation" / study / "mega_study_evaluation.py"
    if not script.is_file():
        raise FileNotFoundError(f"Evaluation script not found: {script}")
    eval_out_dir.mkdir(parents=True, exist_ok=True)
    gensim_dir = REF_DIR / "cache" / "gensim"
    gensim_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["GENSIM_DATA_DIR"] = str(gensim_dir)
    env["MPLBACKEND"] = "Agg"

    cmd = [
        sys.executable,
        str(script),
        "--human-data",
        str(human_csv),
        "--twin-data",
        str(twin_csv),
        "--output-dir",
        str(eval_out_dir),
    ]
    subprocess.run(cmd, cwd=str(eval_out_dir), env=env, check=True)
    ind_csv = eval_out_dir / "meta analysis individual level.csv"
    meta_csv = eval_out_dir / "meta analysis.csv"
    if not ind_csv.is_file():
        raise FileNotFoundError(f"Expected evaluation output missing: {ind_csv}")
    return ind_csv, meta_csv


def golden_human_roundtrip_check(study: str) -> dict[str, Any]:
    """Verify survey_json_with_human_response -> CSV -> mega_study_evaluation yields sd_ratio == 1.0."""
    parquet_path = MEGA_STUDY_DATA_DIR / f"{study}-00000-of-00001.parquet"
    df = pd.read_parquet(parquet_path)
    records = [(str(row.PID), json.loads(str(row.survey_json_with_human_response))) for row in df.itertuples(index=False)]

    tmpl = find_reference_csv_template(study)
    stage_dir = RUNS_DIR / "_golden_check" / study
    stage_dir.mkdir(parents=True, exist_ok=True)
    human_csv = stage_dir / "human_roundtrip.csv"
    export_survey_jsons_to_eval_csv(records, study=study, out_csv=human_csv, template_csv=tmpl)

    ind_csv, _ = run_official_mega_eval(
        study=study,
        human_csv=human_csv,
        twin_csv=human_csv,
        eval_out_dir=stage_dir / "eval",
    )
    ind_df = load_individual_level_csv(ind_csv)
    rows = score_individual_level_df(ind_df, study_name=study)
    return {
        "study": study,
        "expected_n": len(df),
        "outcomes": rows,
        "human_csv": str(human_csv),
    }


def _baseline_comparison_for_study(
    study: str,
    valid_pids: set[str] | None,
    full_expected_n: int,
) -> list[dict[str, Any]]:
    results_root = UPSTREAM_DIR / "results" / study
    out: list[dict[str, Any]] = []
    subset_needed = valid_pids is not None and len(valid_pids) < full_expected_n

    for spec in PUBLISHED_BASELINE_SPECS:
        spec_dir = resolve_spec_dir(results_root, spec["spec_prefixes"])
        if spec_dir is None:
            continue
        ind_path = spec_dir / "meta analysis individual level.csv.gz"
        if not ind_path.is_file():
            continue
        ind_df = load_individual_level_csv(ind_path)
        full_rows = score_individual_level_df(ind_df, study_name=study)
        sub_rows = score_individual_level_df(ind_df, valid_pids=valid_pids, study_name=study) if subset_needed else full_rows
        sub_by_out = {r["outcome"]: r for r in sub_rows}

        for r in full_rows:
            sr = sub_by_out.get(r["outcome"], {})
            out.append(
                {
                    "model": spec["label"],
                    "temperature": spec["temperature"],
                    "outcome": r["outcome"],
                    "full_paired_n": r["paired_n"],
                    "full_human_sd": r["human_sd"],
                    "full_twin_sd": r["twin_sd"],
                    "full_sd_ratio": r["sd_ratio"],
                    "matched_paired_n": sr.get("paired_n", r["paired_n"]),
                    "matched_human_sd": sr.get("human_sd", r["human_sd"]),
                    "matched_twin_sd": sr.get("twin_sd", r["twin_sd"]),
                    "matched_sd_ratio": sr.get("sd_ratio", r["sd_ratio"]),
                }
            )
    return out


def score_study_run(
    run_name: str,
    study: str,
    *,
    completed_only: bool = False,
    target_pids: set[str] | None = None,
) -> dict[str, Any]:
    run_study_dir = RUNS_DIR / run_name / study
    db_path = run_study_dir / "records.sqlite"
    if not db_path.is_file():
        raise FileNotFoundError(f"Run SQLite not found: {db_path}")

    parquet_path = MEGA_STUDY_DATA_DIR / f"{study}-00000-of-00001.parquet"
    df_pq = pd.read_parquet(parquet_path)
    if target_pids is not None:
        df_pq = df_pq[df_pq["PID"].map(normalize_pid).isin(target_pids)].copy()

    conn = sqlite3.connect(str(db_path))
    try:
        rows_db = conn.execute(
            "SELECT pid, parsed_json, status FROM responses"
        ).fetchall()
    finally:
        conn.close()

    by_pid: dict[str, tuple[str | None, str]] = {
        pid: (parsed_json, status) for pid, parsed_json, status in rows_db
    }

    status_counts: dict[str, int] = {}
    human_records: list[tuple[str, dict[str, Any]]] = []
    twin_records: list[tuple[str, dict[str, Any]]] = []
    valid_pids: set[str] = set()

    for row in df_pq.itertuples(index=False):
        raw_pid = str(row.PID)
        pid = normalize_pid(raw_pid)
        sj_raw = str(row.survey_json_with_human_response)
        human_records.append((pid, json.loads(sj_raw)))

        db_entry = by_pid.get(pid)
        if db_entry is None:
            status_counts["missing"] = status_counts.get("missing", 0) + 1
            if not completed_only:
                twin_records.append((pid, impute_survey_json(sj_raw, None)))
            continue

        parsed_json_str, status = db_entry
        status_counts[status] = status_counts.get(status, 0) + 1
        if status in SUCCESS_STATUSES and parsed_json_str:
            valid_pids.add(pid)
            parsed_obj = json.loads(parsed_json_str)
            twin_records.append((pid, impute_survey_json(sj_raw, parsed_obj)))
        else:
            if not completed_only:
                twin_records.append((pid, impute_survey_json(sj_raw, None)))

    tmpl = find_reference_csv_template(study)
    suffix = "_sub100" if target_pids is not None else ""
    human_csv = run_study_dir / f"human_answers{suffix}.csv"
    twin_csv = run_study_dir / f"qwen_twin_answers{suffix}.csv"
    export_survey_jsons_to_eval_csv(twin_records, study=study, out_csv=twin_csv, template_csv=tmpl)
    dropped_incomplete_pids = _filter_strict_twin_csv(study, twin_csv)
    if completed_only or dropped_incomplete_pids:
        kept = valid_pids.difference(map(normalize_pid, dropped_incomplete_pids))
        if completed_only:
            human_records = [(pid, survey) for pid, survey in human_records if pid in kept]
    export_survey_jsons_to_eval_csv(human_records, study=study, out_csv=human_csv, template_csv=tmpl)

    eval_dir = run_study_dir / f"eval{suffix}"
    ind_csv, meta_csv = run_official_mega_eval(
        study=study,
        human_csv=human_csv,
        twin_csv=twin_csv,
        eval_out_dir=eval_dir,
    )
    ind_df = load_individual_level_csv(ind_csv)
    qwen_outcomes = score_individual_level_df(ind_df, study_name=study)

    extra_diag: dict[str, Any] = {}
    if dropped_incomplete_pids:
        extra_diag["dropped_incomplete_twin_pids"] = dropped_incomplete_pids
    if study == "targeting_fairness":
        h_fair = pd.to_numeric(
            ind_df[(ind_df["respondent_type"] == "human") & (ind_df["variable_name"] == "fair1")]["value_num"],
            errors="coerce",
        ).dropna()
        t_fair = pd.to_numeric(
            ind_df[(ind_df["respondent_type"] == "twin") & (ind_df["variable_name"] == "fair1")]["value_num"],
            errors="coerce",
        ).dropna()
        extra_diag["human_pct_7"] = float((h_fair == 7).mean()) if len(h_fair) else float("nan")
        extra_diag["qwen_pct_7"] = float((t_fair == 7).mean()) if len(t_fair) else float("nan")

        baseline_pct_7: dict[str, float] = {}
        results_root = UPSTREAM_DIR / "results" / study
        for spec in PUBLISHED_BASELINE_SPECS:
            spec_dir = resolve_spec_dir(results_root, spec["spec_prefixes"])
            if spec_dir is None:
                continue
            ind_path = spec_dir / "meta analysis individual level.csv.gz"
            if not ind_path.is_file():
                continue
            bdf = load_individual_level_csv(ind_path)
            bt = pd.to_numeric(
                bdf[(bdf["respondent_type"] == "twin") & (bdf["variable_name"] == "fair1")]["value_num"],
                errors="coerce",
            ).dropna()
            if len(bt):
                baseline_pct_7[spec["label"]] = float((bt == 7).mean())
        extra_diag["baseline_pct_7"] = baseline_pct_7

    baselines = _baseline_comparison_for_study(
        study=study,
        valid_pids=valid_pids,
        full_expected_n=len(df_pq),
    )

    succeeded_n = sum(status_counts.get(s, 0) for s in SUCCESS_STATUSES)
    report = {
        "run_name": run_name,
        "study": study,
        "expected_n": len(df_pq),
        "succeeded_n": succeeded_n,
        "status_counts": status_counts,
        "qwen_outcomes": qwen_outcomes,
        "baselines": baselines,
        "extra": extra_diag,
        "eval_individual_csv": str(ind_csv),
        "eval_meta_csv": str(meta_csv),
    }
    summary_name = f"score_summary{'_sub100' if target_pids is not None else ''}.json"
    (run_study_dir / summary_name).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report
