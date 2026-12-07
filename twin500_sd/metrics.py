"""Standard deviation ratio computation and upstream baseline verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .constants import (
    BASELINES_CSV,
    EXCLUDED_OUTCOMES,
    PUBLISHED_BASELINE_SPECS,
    STUDIES,
    UPSTREAM_DIR,
    normalize_pid,
)


def compute_sd_metrics(
    human_vals: np.ndarray | pd.Series | list[float],
    twin_vals: np.ndarray | pd.Series | list[float],
) -> dict[str, float | int]:
    """Compute SD ratio = std(twin, ddof=0) / std(human, ddof=0) on paired valid observations."""
    h_arr = pd.to_numeric(pd.Series(human_vals), errors="coerce").to_numpy(dtype=float)
    t_arr = pd.to_numeric(pd.Series(twin_vals), errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(h_arr) & np.isfinite(t_arr)
    h = h_arr[mask]
    t = t_arr[mask]
    n = int(len(h))
    if n < 2:
        return {
            "paired_n": n,
            "human_sd": float("nan"),
            "twin_sd": float("nan"),
            "sd_ratio": float("nan"),
            "human_mean": float(np.mean(h)) if n == 1 else float("nan"),
            "twin_mean": float(np.mean(t)) if n == 1 else float("nan"),
            "pearson_r": float("nan"),
        }

    h_sd = float(np.std(h, ddof=0))
    t_sd = float(np.std(t, ddof=0))
    h_mean = float(np.mean(h))
    t_mean = float(np.mean(t))

    if h_sd == 0.0:
        sd_ratio = float("nan")
        r = float("nan") if t_sd == 0.0 else 0.0
    elif t_sd == 0.0:
        sd_ratio = 0.0
        r = 0.0
    else:
        sd_ratio = t_sd / h_sd
        r = float(np.corrcoef(h, t)[0, 1])

    return {
        "paired_n": n,
        "human_sd": h_sd,
        "twin_sd": t_sd,
        "sd_ratio": sd_ratio,
        "human_mean": h_mean,
        "twin_mean": t_mean,
        "pearson_r": r,
    }


def load_individual_level_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["pid_norm"] = df["TWIN_ID"].map(normalize_pid)
    df["value_num"] = pd.to_numeric(df["value"], errors="coerce")
    return df


def score_individual_level_df(
    df: pd.DataFrame,
    valid_pids: set[str] | None = None,
    study_name: str | None = None,
) -> list[dict[str, object]]:
    """Compute per-outcome SD metrics from an individual-level human+twin DataFrame."""
    work = df
    if valid_pids is not None:
        work = work[work["pid_norm"].isin(valid_pids)]

    humans = work[work["respondent_type"] == "human"].copy()
    twins = work[work["respondent_type"] == "twin"].copy()

    outcomes = list(dict.fromkeys(humans["variable_name"].tolist()))
    rows: list[dict[str, object]] = []
    for var in outcomes:
        if var in EXCLUDED_OUTCOMES:
            continue
        h_sub = humans[humans["variable_name"] == var][["pid_norm", "value_num"]].rename(
            columns={"value_num": "h"}
        )
        t_sub = twins[twins["variable_name"] == var][["pid_norm", "value_num"]].rename(
            columns={"value_num": "t"}
        )
        merged = pd.merge(h_sub, t_sub, on="pid_norm", how="inner")
        stats = compute_sd_metrics(merged["h"], merged["t"])
        rows.append(
            {
                "study": study_name,
                "outcome": var,
                **stats,
            }
        )
    return rows


def resolve_spec_dir(study_dir: Path, prefixes: list[str]) -> Path | None:
    if not study_dir.is_dir():
        return None
    dirs = sorted([p for p in study_dir.iterdir() if p.is_dir()])
    for pref in prefixes:
        for d in dirs:
            if d.name.startswith(pref):
                return d
    return None


def verify_upstream_baselines(studies: Iterable[str] | None = None) -> dict[str, object]:
    """Recompute SD ratios from upstream results/ and verify against Twin500_SD_baselines.csv."""
    selected_studies = list(studies) if studies is not None else list(STUDIES)
    ref_df = pd.read_csv(BASELINES_CSV)
    results_root = UPSTREAM_DIR / "results"
    if not results_root.is_dir():
        raise FileNotFoundError(f"Upstream results dir not found: {results_root}")

    recomputed_rows: list[dict[str, object]] = []
    for spec in PUBLISHED_BASELINE_SPECS:
        for study in selected_studies:
            spec_dir = resolve_spec_dir(results_root / study, spec["spec_prefixes"])
            if spec_dir is None:
                continue
            csv_path = spec_dir / "meta analysis individual level.csv.gz"
            if not csv_path.is_file():
                continue
            ind_df = load_individual_level_csv(csv_path)
            for row in score_individual_level_df(ind_df, study_name=study):
                recomputed_rows.append(
                    {
                        "figure": spec["figure"],
                        "model": spec["label"],
                        "temperature": spec["temperature"],
                        "spec_dir": spec_dir.name,
                        **row,
                    }
                )

    recomp_df = pd.DataFrame(recomputed_rows)

    # Compare overlapping rows with Twin500_SD_baselines.csv
    ref_cmp = ref_df.copy()
    ref_cmp["model_key"] = ref_cmp.apply(
        lambda r: "GPT-4.1 (Fig. 18)" if (r["model"] == "GPT-4.1" and float(r["temperature"]) == 0.0) else r["model"],
        axis=1,
    )
    merged = pd.merge(
        recomp_df,
        ref_cmp,
        left_on=["model", "study", "outcome"],
        right_on=["model_key", "study", "outcome"],
        suffixes=("_recomp", "_ref"),
    )
    valid_cmp = merged.dropna(subset=["sd_ratio_recomp", "sd_ratio_ref"])
    max_abs_diff = float(np.max(np.abs(valid_cmp["sd_ratio_recomp"] - valid_cmp["sd_ratio_ref"]))) if len(valid_cmp) else float("nan")

    # Cross-study means per model
    summary = []
    for spec in PUBLISHED_BASELINE_SPECS:
        sub = recomp_df[recomp_df["model"] == spec["label"]]
        valid = sub.dropna(subset=["sd_ratio"])
        summary.append(
            {
                "model": spec["label"],
                "temperature": spec["temperature"],
                "n_outcomes": int(len(valid)),
                "mean_sd_ratio": float(valid["sd_ratio"].mean()) if len(valid) else float("nan"),
            }
        )

    return {
        "studies_checked": selected_studies,
        "matched_rows": int(len(merged)),
        "max_abs_diff_vs_csv": max_abs_diff,
        "model_summaries": summary,
        "rows": recomp_df,
    }
