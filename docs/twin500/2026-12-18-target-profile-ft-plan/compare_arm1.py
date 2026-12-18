"""Compare downstream 4-study T=0 results across Base, FT-64-disjoint, and FT-64-target."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PLAN_DIR = Path(__file__).resolve().parent
REPO_ROOT = PLAN_DIR.parents[2]
RUNS_DIR = REPO_ROOT / "ref" / "twin500_sd" / "runs"
MANIFEST_PATH = PLAN_DIR / "target_split_manifest.json"

MODELS = [
    ("Base", "qwen35-9b-t0-nothink"),
    ("FT-64-disjoint", "qwen35-9b-ft64-answer-only-t0-nothink"),
    ("FT-64-target", "qwen35-9b-ft64-target-answer-only-t0-nothink"),
]
STUDIES = [
    "hiring_algorithms",
    "preference_redistribution",
    "privacy",
    "targeting_fairness",
]


def _extract_outcomes(summary: dict) -> list[dict]:
    """Normalize outcome dicts from score_summary_sub100.json."""
    qwen = summary.get("qwen_outcomes", summary.get("outcomes", []))
    if isinstance(qwen, dict):
        qwen = list(qwen.values())
    return [o for o in qwen if isinstance(o, dict)]


def build_overall_comparison() -> pd.DataFrame:
    """Build per-study and cross-study overall metrics from summary JSONs."""
    rows: list[dict] = []
    for model_label, run_name in MODELS:
        all_rs: list[float] = []
        for study in STUDIES:
            summary_path = RUNS_DIR / run_name / study / "score_summary_sub100.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            outcomes = _extract_outcomes(summary)
            sd_ratios = [o["sd_ratio"] for o in outcomes if o.get("sd_ratio") is not None]
            rs = [
                o["r"] if "r" in o else o.get("pearson_r")
                for o in outcomes
            ]
            rs = [x for x in rs if x is not None]
            all_rs.extend(rs)
            rows.append(
                {
                    "model": model_label,
                    "run_name": run_name,
                    "study": study,
                    "n_outcomes": len(sd_ratios),
                    "status_counts": json.dumps(summary.get("status_counts", {}), sort_keys=True),
                    "mean_sd_ratio": float(np.mean(sd_ratios)),
                    "mean_r": float(np.mean(rs)) if rs else np.nan,
                }
            )

        cross_path = RUNS_DIR / run_name / "cross_study_summary.json"
        cross = json.loads(cross_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "model": model_label,
                "run_name": run_name,
                "study": "OVERALL_48",
                "n_outcomes": int(cross["n_outcomes"]),
                "status_counts": "",
                "mean_sd_ratio": float(cross["mean_sd_ratio"]),
                "mean_r": float(np.mean(all_rs)) if all_rs else np.nan,
            }
        )
    return pd.DataFrame(rows)


def compute_subset_rows(subset_name: str, subset_pids: set[str]) -> list[dict]:
    """Compute per-study and overall metrics restricted to a PID subset."""
    rows: list[dict] = []
    for model_label, run_name in MODELS:
        all_sd_ratios: list[float] = []
        all_rs: list[float] = []
        all_maes: list[float] = []
        distinct_pids: set[str] = set()

        for study in STUDIES:
            csv_path = RUNS_DIR / run_name / study / "eval_sub100" / "meta analysis individual level.csv"
            df = pd.read_csv(csv_path)
            df["TWIN_ID"] = df["TWIN_ID"].astype(str).str.replace(r"\.0$", "", regex=True)
            sub = df[df["TWIN_ID"].isin(subset_pids)].copy()

            twin_types = [t for t in sub["respondent_type"].unique().tolist() if t != "human"]
            twin_type = twin_types[0]
            piv = sub.pivot_table(
                index=["TWIN_ID", "variable_name"],
                columns="respondent_type",
                values="value",
                aggfunc="first",
            ).reset_index()

            st_sd: list[float] = []
            st_r: list[float] = []
            st_mae: list[float] = []
            for _, group in piv.groupby("variable_name"):
                paired = group.dropna(subset=["human", twin_type])
                if len(paired) < 3:
                    continue
                h = paired["human"].astype(float).to_numpy()
                t = paired[twin_type].astype(float).to_numpy()
                hsd = float(np.std(h, ddof=1))
                tsd = float(np.std(t, ddof=1))
                sdr = tsd / hsd if hsd > 0 else np.nan
                r = float(np.corrcoef(h, t)[0, 1]) if (hsd > 0 and tsd > 0) else np.nan
                mae = float(np.mean(np.abs(h - t)))
                if not np.isnan(sdr):
                    st_sd.append(sdr)
                    all_sd_ratios.append(sdr)
                if not np.isnan(r):
                    st_r.append(r)
                    all_rs.append(r)
                st_mae.append(mae)
                all_maes.append(mae)

            paired_pids = set(piv.dropna(subset=["human", twin_type])["TWIN_ID"].astype(str))
            distinct_pids.update(paired_pids)
            rows.append(
                {
                    "subset": subset_name,
                    "model": model_label,
                    "run_name": run_name,
                    "study": study,
                    "n_pids": len(paired_pids),
                    "n_outcomes": len(st_sd),
                    "mean_sd_ratio": float(np.mean(st_sd)) if st_sd else np.nan,
                    "mean_r": float(np.mean(st_r)) if st_r else np.nan,
                    "mean_mae": float(np.mean(st_mae)) if st_mae else np.nan,
                }
            )

        rows.append(
            {
                "subset": subset_name,
                "model": model_label,
                "run_name": run_name,
                "study": "OVERALL_48",
                "n_pids": len(distinct_pids),
                "n_outcomes": len(all_sd_ratios),
                "mean_sd_ratio": float(np.mean(all_sd_ratios)) if all_sd_ratios else np.nan,
                "mean_r": float(np.mean(all_rs)) if all_rs else np.nan,
                "mean_mae": float(np.mean(all_maes)) if all_maes else np.nan,
            }
        )
    return rows


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    seen_pids = {str(pid) for pid in manifest["train_64_target_pids"]}
    unseen_pids = {str(pid) for pid in manifest["unseen_294_eval_pids"]}

    overall_df = build_overall_comparison()
    overall_out = PLAN_DIR / "downstream_overall_comparison.csv"
    overall_df.to_csv(overall_out, index=False)

    subset_rows = compute_subset_rows("seen_64", seen_pids) + compute_subset_rows("unseen_294", unseen_pids)
    subset_df = pd.DataFrame(subset_rows)
    subset_out = PLAN_DIR / "downstream_seen_vs_unseen.csv"
    subset_df.to_csv(subset_out, index=False)

    print(f"Wrote {overall_out}")
    print(overall_df.to_string(index=False))
    print(f"\nWrote {subset_out}")
    print(subset_df.to_string(index=False))


if __name__ == "__main__":
    main()
