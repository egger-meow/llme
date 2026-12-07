"""Mini Figure 17 evaluation, variance decomposition, paired bootstrap CIs, and plots for fine-tuning."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .constants import EXCLUDED_OUTCOMES, PUBLISHED_BASELINE_SPECS, ROOT, RUNS_DIR, UPSTREAM_DIR
from .finetune_data import FINETUNE_EVAL_STUDIES
from .metrics import load_individual_level_csv, resolve_spec_dir
from .report_fig17 import compute_vector_metrics_full, fisher_z_average, load_dv_summary

LLM_HOME = Path("/home/cthou/NAS2/cthou/llm")

FINETUNE_GPT41_T0_SPEC = {
    "label": "Fine-tuned GPT-4.1 (T=0)",
    "figure": "G.2",
    "temperature": 0.0,
    "spec_prefixes": ["full_persona_fine_tuned_temperature_0_"],
}

ALL_PUBLISHED_SPECS_WITH_FT0 = PUBLISHED_BASELINE_SPECS + [FINETUNE_GPT41_T0_SPEC]


def decompose_variance(values: np.ndarray, group_codes: np.ndarray) -> dict[str, float]:
    """Law of Total Variance decomposition (ddof=0): V_total == V_within + V_between."""
    arr = np.asarray(values, dtype=float)
    grp = np.asarray(group_codes)
    n = len(arr)
    if n < 2:
        return {
            "v_total": float("nan"),
            "v_within": float("nan"),
            "v_between": float("nan"),
            "total_sd": float("nan"),
            "within_sd": float("nan"),
            "between_sd": float("nan"),
            "between_var_share": float("nan"),
        }

    mu = float(np.mean(arr))
    v_total = float(np.mean((arr - mu) ** 2))
    v_within = 0.0
    v_between = 0.0
    for code in np.unique(grp):
        sub = arr[grp == code]
        w = len(sub) / n
        mu_g = float(np.mean(sub))
        v_g = float(np.mean((sub - mu_g) ** 2))
        v_within += w * v_g
        v_between += w * ((mu_g - mu) ** 2)

    return {
        "v_total": v_total,
        "v_within": v_within,
        "v_between": v_between,
        "total_sd": float(np.sqrt(max(0.0, v_total))),
        "within_sd": float(np.sqrt(max(0.0, v_within))),
        "between_sd": float(np.sqrt(max(0.0, v_between))),
        "between_var_share": float(v_between / v_total) if v_total > 0.0 else float("nan"),
    }


def outcome_arm_for_pid(study: str, outcome: str, pid: str, pid_arms: dict[str, str]) -> str:
    """Return exact treatment condition arm for Law of Total Variance decomposition."""
    arm = pid_arms.get(pid, "ALL")
    if study in ("targeting_fairness", "privacy"):
        return arm
    if study == "hiring_algorithms" and outcome.startswith("job"):
        job_num = int(outcome.split("_", 1)[0].replace("job", ""))
        is_algo = arm == "AlgorithmicHiring"
        if job_num in (1, 3):
            return "algo" if is_algo else "team"
        return "team" if is_algo else "algo"
    return "ALL"


def _load_qwen_sub100_ind(run_name: str, study: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    run_study_dir = RUNS_DIR / run_name / study
    ind_csv = run_study_dir / "eval_sub100" / "meta analysis individual level.csv"
    if not ind_csv.is_file():
        raise FileNotFoundError(f"Missing sub100 eval CSV: {ind_csv}. Run `score --pids-file ...` first.")
    sc_path = run_study_dir / "score_summary_sub100.json"
    sc = json.loads(sc_path.read_text(encoding="utf-8")) if sc_path.is_file() else {}
    return load_individual_level_csv(ind_csv), sc


def _load_study_sql_statuses(run_name: str, study: str, target_pids: set[str]) -> dict[str, int]:
    db_path = RUNS_DIR / run_name / study / "records.sqlite"
    if not db_path.is_file():
        return {"missing": len(target_pids)}
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("SELECT pid, status FROM responses").fetchall()
    finally:
        conn.close()
    counts: dict[str, int] = {}
    seen = set()
    for pid, st in rows:
        if pid in target_pids:
            seen.add(pid)
            counts[st] = counts.get(st, 0) + 1
    miss = len(target_pids - seen)
    if miss:
        counts["missing"] = miss
    return counts


def _summarize_model_over_outcomes(rows: list[dict[str, Any]], model: str) -> dict[str, Any]:
    df = pd.DataFrame(rows)
    if df.empty:
        return {"model": model, "n_outcomes": 0}
    valid_sd = df.dropna(subset=["sd_ratio"])
    valid_w = df.dropna(subset=["within_sd_ratio"])
    valid_r = df.dropna(subset=["pearson_r"])
    valid_acc = df.dropna(subset=["accuracy"])
    valid_g = df.dropna(subset=["glass_delta_abs"])
    study_macro = valid_sd.groupby("study")["sd_ratio"].mean()
    study_macro_w = valid_w.groupby("study")["within_sd_ratio"].mean()
    return {
        "model": model,
        "n_outcomes": int(len(valid_sd)),
        "sd_ratio_mean": float(valid_sd["sd_ratio"].mean()),
        "sd_ratio_std": float(valid_sd["sd_ratio"].std(ddof=1)) if len(valid_sd) > 1 else float("nan"),
        "sd_ratio_median": float(valid_sd["sd_ratio"].median()),
        "within_sd_ratio_mean": float(valid_w["within_sd_ratio"].mean()) if len(valid_w) else float("nan"),
        "fisher_z_r_weighted": fisher_z_average(valid_r["pearson_r"].to_numpy(), valid_r["paired_n"].to_numpy()),
        "accuracy_mean": float(valid_acc["accuracy"].mean()) if len(valid_acc) else float("nan"),
        "mae_mean": float(valid_sd["mae"].mean()),
        "glass_delta_abs_mean": float(valid_g["glass_delta_abs"].mean()) if len(valid_g) else float("nan"),
        "study_macro_sd_ratio": float(study_macro.mean()),
        "study_macro_within_sd_ratio": float(study_macro_w.mean()) if len(study_macro_w) else float("nan"),
    }


def run_paired_bootstrap(
    outcome_vectors: list[dict[str, Any]],
    model_names: list[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, dict[str, tuple[float, float]]]]:
    """Arm-stratified paired respondent bootstrap (B=2000) for all models and FT deltas."""
    rng = np.random.default_rng(seed)

    # Group outcomes by study so all outcomes in the same study share the exact resampled PID cohort
    by_study: dict[str, list[dict[str, Any]]] = {}
    for ov in outcome_vectors:
        by_study.setdefault(ov["study"], []).append(ov)

    # Metric accumulators per model
    boot_vals: dict[str, dict[str, list[float]]] = {
        m: {k: [] for k in ("sd_ratio", "within_sd_ratio", "fisher_r", "accuracy", "mae", "glass_delta_abs", "study_macro_sd_ratio")}
        for m in model_names
    }
    delta_pairs = [
        ("Qwen3.5-9B (FT-64, T=0)", "Qwen3.5-9B (Orig, T=0)", "Qwen_FT_minus_Orig"),
        ("Fine-tuned GPT-4.1 (T=0)", "GPT-4.1 (Fig. 18)", "GPT41_T0_FT_minus_Orig"),
        ("Fine-tuned GPT-4.1", "GPT-4.1", "GPT41_T07_FT_minus_Orig"),
    ]
    delta_pairs = [dp for dp in delta_pairs if dp[0] in model_names and dp[1] in model_names]
    boot_deltas: dict[str, dict[str, list[float]]] = {
        name: {k: [] for k in ("sd_ratio", "within_sd_ratio", "fisher_r", "accuracy", "mae", "glass_delta_abs", "study_macro_sd_ratio")}
        for _, _, name in delta_pairs
    }

    # Pre-build study stratum index lists per outcome
    study_strata_pids: dict[str, dict[str, list[int]]] = {}
    for st, ovs in by_study.items():
        # All outcomes within a study use the common PIDs of that outcome; if paired PIDs vary slightly (e.g. NaN),
        # build a mapping pid -> idx per outcome and resample canonical cohort PIDs stratified by sampling arm.
        all_study_pids = sorted({p for ov in ovs for p in ov["pids"]}, key=lambda x: (int(x) if x.isdigit() else 10**9, x))
        pid_to_pos = {p: i for i, p in enumerate(all_study_pids)}
        strata_pos: dict[str, list[int]] = {}
        first_arms = ovs[0]["sample_arms"]
        for p in all_study_pids:
            strata_pos.setdefault(first_arms[p], []).append(pid_to_pos[p])
        study_strata_pids[st] = {"all_pids": all_study_pids, "strata": strata_pos}
        for ov in ovs:
            ov["pos_lookup"] = {p: i for i, p in enumerate(ov["pids"])}
            ov["global_to_local"] = np.array([ov["pos_lookup"].get(p, -1) for p in all_study_pids], dtype=int)

    for _ in range(n_boot):
        # Resample global indices once per study inside each stratum
        sampled_global_by_study: dict[str, np.ndarray] = {}
        for st, sinfo in study_strata_pids.items():
            chosen_idx: list[np.ndarray] = []
            for pos_list in sinfo["strata"].values():
                arr = np.asarray(pos_list, dtype=int)
                chosen_idx.append(rng.choice(arr, size=len(arr), replace=True))
            sampled_global_by_study[st] = np.concatenate(chosen_idx)

        rep_metrics: dict[str, dict[str, float]] = {}
        for m in model_names:
            sd_list: list[float] = []
            w_list: list[float] = []
            r_list: list[float] = []
            w_r_list: list[int] = []
            acc_list: list[float] = []
            mae_list: list[float] = []
            g_list: list[float] = []
            st_sds: dict[str, list[float]] = {st: [] for st in by_study}

            for ov in outcome_vectors:
                g_sel = sampled_global_by_study[ov["study"]]
                loc = ov["global_to_local"][g_sel]
                loc = loc[loc >= 0]
                h = ov["human"][loc]
                t = ov["models"][m][loc]
                arm_codes = ov["arm_codes"][loc]
                dv_range = ov["dv_range"]

                h_sd = float(np.std(h, ddof=0))
                t_sd = float(np.std(t, ddof=0))
                sd_rat = (t_sd / h_sd) if h_sd > 0 else float("nan")
                mae = float(np.mean(np.abs(h - t)))
                acc = (1.0 - mae / dv_range) if np.isfinite(dv_range) and dv_range > 0 else float("nan")
                g_abs = abs((float(np.mean(t)) - float(np.mean(h))) / h_sd) if h_sd > 0 else float("nan")

                if h_sd == 0.0 or t_sd == 0.0:
                    r_val = 0.0
                else:
                    hm = h - np.mean(h)
                    tm = t - np.mean(t)
                    denom = float(np.sqrt(np.sum(hm * hm) * np.sum(tm * tm)))
                    r_val = float(np.sum(hm * tm) / denom) if denom > 0 else 0.0

                hw = decompose_variance(h, arm_codes)["within_sd"]
                tw = decompose_variance(t, arm_codes)["within_sd"]
                w_rat = (tw / hw) if hw > 0 else float("nan")

                if np.isfinite(sd_rat):
                    sd_list.append(sd_rat)
                    st_sds[ov["study"]].append(sd_rat)
                if np.isfinite(w_rat):
                    w_list.append(w_rat)
                r_list.append(r_val)
                w_r_list.append(len(h))
                if np.isfinite(acc):
                    acc_list.append(acc)
                mae_list.append(mae)
                if np.isfinite(g_abs):
                    g_list.append(g_abs)

            fz = fisher_z_average(r_list, w_r_list)
            macro = float(np.mean([np.mean(v) for v in st_sds.values() if v]))
            rmap = {
                "sd_ratio": float(np.mean(sd_list)),
                "within_sd_ratio": float(np.mean(w_list)),
                "fisher_r": fz,
                "accuracy": float(np.mean(acc_list)),
                "mae": float(np.mean(mae_list)),
                "glass_delta_abs": float(np.mean(g_list)),
                "study_macro_sd_ratio": macro,
            }
            rep_metrics[m] = rmap
            for k, val in rmap.items():
                boot_vals[m][k].append(val)

        for m_a, m_b, dname in delta_pairs:
            for k in boot_deltas[dname]:
                boot_deltas[dname][k].append(rep_metrics[m_a][k] - rep_metrics[m_b][k])

    ci_rows: list[dict[str, Any]] = []
    ci_lookup: dict[str, dict[str, tuple[float, float]]] = {}
    for m in model_names:
        ci_lookup[m] = {}
        for metric, vals in boot_vals[m].items():
            arr = np.asarray(vals, dtype=float)
            lo, hi = float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
            ci_lookup[m][metric] = (lo, hi)
            ci_rows.append(
                {
                    "subject": m,
                    "kind": "model",
                    "metric": metric,
                    "boot_mean": float(np.mean(arr)),
                    "boot_se": float(np.std(arr, ddof=1)),
                    "ci95_low": lo,
                    "ci95_high": hi,
                }
            )

    for _, _, dname in delta_pairs:
        for metric, vals in boot_deltas[dname].items():
            arr = np.asarray(vals, dtype=float)
            lo, hi = float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
            ci_rows.append(
                {
                    "subject": dname,
                    "kind": "paired_delta",
                    "metric": metric,
                    "boot_mean": float(np.mean(arr)),
                    "boot_se": float(np.std(arr, ddof=1)),
                    "ci95_low": lo,
                    "ci95_high": hi,
                }
            )

    return pd.DataFrame(ci_rows), ci_lookup


def _plot_mini_fig17(
    summary_df: pd.DataFrame,
    ci_lookup: dict[str, dict[str, tuple[float, float]]],
    out_path: Path,
) -> None:
    models = summary_df["model"].tolist()
    y = np.arange(len(models))
    panels = [
        ("fisher_z_r_weighted", "fisher_r", "Correlation (Fisher-z Pearson r)", None),
        ("accuracy_mean", "accuracy", "Accuracy (1 - MAE / Range)", None),
        ("sd_ratio_mean", "sd_ratio", "Total SD Ratio (SD_twin / SD_human)", 1.0),
        ("within_sd_ratio_mean", "within_sd_ratio", "Within-Treatment SD Ratio", 1.0),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), sharey=True)
    for ax, (col, ci_key, title, ref_line) in zip(axes.flat, panels):
        vals = summary_df[col].to_numpy(dtype=float)
        err_lo = [max(0.0, v - ci_lookup[m][ci_key][0]) if m in ci_lookup else 0.0 for m, v in zip(models, vals)]
        err_hi = [max(0.0, ci_lookup[m][ci_key][1] - v) if m in ci_lookup else 0.0 for m, v in zip(models, vals)]
        colors = [
            "#d95f02" if "Qwen3.5-9B (FT" in m else ("#1b9e77" if "Qwen3.5-9B (Orig" in m else ("#7570b3" if "Fine-tuned" in m else "#4c72b0"))
            for m in models
        ]
        ax.barh(y, vals, xerr=[err_lo, err_hi], color=colors, alpha=0.88, capsize=3, height=0.65)
        if ref_line is not None:
            ax.axvline(ref_line, color="#222222", linestyle="--", linewidth=1.1, label="Human = 1.0")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.invert_yaxis()
        for yi, v in enumerate(vals):
            ax.text(v + (err_hi[yi] if len(err_hi) > yi else 0.0) + 0.015, yi, f"{v:.3f}", va="center", fontsize=8)

    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels(models, fontsize=9)
    axes[1, 0].set_yticks(y)
    axes[1, 0].set_yticklabels(models, fontsize=9)
    fig.suptitle(
        "Mini Figure 17: Qwen3.5-9B (Before vs After SFT) & Published Baselines\n"
        "(4 Studies × 100 Stratified PIDs, 48 Outcomes, Paired 95% Bootstrap CIs)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_distributions(
    dist_payloads: list[tuple[str, dict[str, np.ndarray], tuple[float, float] | None]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2))
    palette = {
        "Human": "#222222",
        "Qwen3.5-9B (Orig, T=0)": "#1b9e77",
        "Qwen3.5-9B (FT-64, T=0)": "#d95f02",
        "GPT-4.1 (Fig. 18)": "#377eb8",
        "Fine-tuned GPT-4.1 (T=0)": "#984ea3",
    }
    for ax, (title, series_map, bins_range) in zip(axes.flat, dist_payloads):
        lo, hi = bins_range if bins_range else (1, 9)
        vals_all = np.concatenate(list(series_map.values()))
        uniq = np.unique(np.round(vals_all, 4))
        if len(uniq) <= 12:
            edges = np.arange(int(np.floor(lo)) - 0.5, int(np.ceil(hi)) + 1.5, 1.0)
        else:
            edges = np.linspace(lo, hi, 10)
        centers = 0.5 * (edges[:-1] + edges[1:])
        width = (edges[1] - edges[0]) / (len(series_map) + 0.8)
        for i, (label, arr) in enumerate(series_map.items()):
            hist, _ = np.histogram(arr, bins=edges)
            pct = 100.0 * hist / max(1, len(arr))
            offset = (i - (len(series_map) - 1) / 2.0) * width
            ax.bar(centers + offset, pct, width=width * 0.92, label=label, color=palette.get(label, "#777777"), alpha=0.85)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel("% of respondents")
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    for j in range(len(dist_payloads), len(axes.flat)):
        axes.flat[j].axis("off")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.985), fontsize=9)
    fig.suptitle("Response Distributions Before vs After Fine-Tuning (Common Paired PIDs)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_before_after_scatter(outcomes_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4))
    study_colors = {
        "targeting_fairness": "#e41a1c",
        "hiring_algorithms": "#377eb8",
        "privacy": "#4daf4a",
        "preference_redistribution": "#984ea3",
    }
    for ax, xcol, ycol, title in [
        (axes[0], "orig_sd_ratio", "ft_sd_ratio", "Total SD Ratio: Qwen Orig vs FT-64"),
        (axes[1], "orig_within_sd_ratio", "ft_within_sd_ratio", "Within-Treatment SD Ratio: Qwen Orig vs FT-64"),
    ]:
        for st, g in outcomes_df.groupby("study"):
            ax.scatter(g[xcol], g[ycol], label=st, color=study_colors.get(st, "#555555"), s=48, alpha=0.85, edgecolors="white", linewidth=0.5)
        lim = max(
            1.25,
            float(np.nanmax([outcomes_df[xcol].max(), outcomes_df[ycol].max()])) * 1.08,
        )
        ax.plot([0, lim], [0, lim], "k--", linewidth=1.0, alpha=0.7, label="y = x (No change)")
        ax.axhline(1.0, color="#666666", linestyle=":", linewidth=1.0)
        ax.axvline(1.0, color="#666666", linestyle=":", linewidth=1.0)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel("Qwen3.5-9B Original (T=0)")
        ax.set_ylabel("Qwen3.5-9B Fine-tuned FT-64 (T=0)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.45)

    axes[0].legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def generate_finetune_eval_report(
    orig_run: str,
    ft_run: str,
    manifest_path: Path,
    out_dir: Path,
    ft_jsonfmt_run: str | None = None,
    adapter_alias: str = "qwen3.5-9b-twin500-ft64",
    n_boot: int = 2000,
) -> dict[str, Any]:
    out_dir = out_dir.resolve()
    root_resolved = ROOT.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dv_df = load_dv_summary()
    dv_lookup: dict[tuple[str, str], tuple[float, float]] = {
        (str(r["study"]), str(r["DV_variable"])): (float(r["dv_min"]), float(r["dv_max"]))
        for _, r in dv_df.iterrows()
    }

    qwen_runs: list[tuple[str, str]] = [
        ("Qwen3.5-9B (Orig, T=0)", orig_run),
        ("Qwen3.5-9B (FT-64, T=0)", ft_run),
    ]
    if ft_jsonfmt_run:
        qwen_runs.append(("Qwen3.5-9B (FT-64 + jsonfmt, T=0)", ft_jsonfmt_run))

    model_names: list[str] = (
        [label for label, _ in qwen_runs]
        + [spec["label"] for spec in ALL_PUBLISHED_SPECS_WITH_FT0]
        + ["Random benchmark"]
    )

    # Load individual-level tables for all models across all 4 studies
    qwen_ind: dict[tuple[str, str], pd.DataFrame] = {}
    parse_telemetry: dict[str, dict[str, Any]] = {}
    for label, rname in qwen_runs:
        parse_telemetry[label] = {}
        for st in FINETUNE_EVAL_STUDIES:
            tpids = set(manifest["eval_studies"][st]["pids"])
            df_ind, sc = _load_qwen_sub100_ind(rname, st)
            qwen_ind[(label, st)] = df_ind
            st_counts = _load_study_sql_statuses(rname, st, tpids)
            succ = st_counts.get("strict", 0) + st_counts.get("repaired", 0)
            parse_telemetry[label][st] = {
                "target_n": len(tpids),
                "succeeded_n": succ,
                "success_rate": succ / max(1, len(tpids)),
                "status_counts": st_counts,
                "eval_dropped": sc.get("extra", {}).get("dropped_incomplete_twin_pids", []),
            }

    base_ind: dict[tuple[str, str], pd.DataFrame] = {}
    for spec in ALL_PUBLISHED_SPECS_WITH_FT0:
        for st in FINETUNE_EVAL_STUDIES:
            sd = resolve_spec_dir(UPSTREAM_DIR / "results" / st, spec["spec_prefixes"])
            if sd and (sd / "meta analysis individual level.csv.gz").is_file():
                base_ind[(spec["label"], st)] = load_individual_level_csv(sd / "meta analysis individual level.csv.gz")

    outcome_vectors: list[dict[str, Any]] = []
    before_after_rows: list[dict[str, Any]] = []
    var_decomp_rows: list[dict[str, Any]] = []
    model_outcome_rows: dict[str, list[dict[str, Any]]] = {m: [] for m in model_names}

    sub_dv = dv_df[dv_df["study"].isin(FINETUNE_EVAL_STUDIES)].copy()
    for _, dvr in sub_dv.iterrows():
        study = str(dvr["study"])
        outcome = str(dvr["DV_variable"])
        if outcome in EXCLUDED_OUTCOMES:
            continue
        dv_min = float(dvr["dv_min"]) if pd.notna(dvr["dv_min"]) else float("nan")
        dv_max = float(dvr["dv_max"]) if pd.notna(dvr["dv_max"]) else float("nan")
        dv_range = (dv_max - dv_min) if (np.isfinite(dv_min) and np.isfinite(dv_max) and dv_max > dv_min) else float("nan")

        st_manifest = manifest["eval_studies"][study]
        target_pids = set(st_manifest["pids"])
        pid_arms = st_manifest["pid_arms"]

        # Build human & twin maps on target_pids for every model (excluding Random benchmark first)
        non_rand_models = [m for m in model_names if m != "Random benchmark"]
        h_series_by_model: dict[str, dict[str, float]] = {}
        t_series_by_model: dict[str, dict[str, float]] = {}
        common_pids = set(target_pids)

        for m in non_rand_models:
            df_src = qwen_ind.get((m, study)) if m in dict(qwen_runs) else base_ind.get((m, study))
            if df_src is None:
                common_pids = set()
                continue
            sub_v = df_src[(df_src["variable_name"] == outcome) & (df_src["pid_norm"].isin(target_pids))]
            h_df = sub_v[sub_v["respondent_type"] == "human"].dropna(subset=["value_num"])
            t_df = sub_v[sub_v["respondent_type"] == "twin"].dropna(subset=["value_num"])
            hm = dict(zip(h_df["pid_norm"], h_df["value_num"].astype(float)))
            tm = dict(zip(t_df["pid_norm"], t_df["value_num"].astype(float)))
            h_series_by_model[m] = hm
            t_series_by_model[m] = tm
            common_pids &= set(hm.keys()) & set(tm.keys())

        ordered_pids = sorted(common_pids, key=lambda p: (int(p) if p.isdigit() else 10**9, p))
        h_vec = np.array([h_series_by_model[non_rand_models[0]][p] for p in ordered_pids], dtype=float)
        arm_strs = [outcome_arm_for_pid(study, outcome, p, pid_arms) for p in ordered_pids]
        unique_arms = sorted(set(arm_strs))
        arm_to_code = {a: idx for idx, a in enumerate(unique_arms)}
        arm_codes = np.array([arm_to_code[a] for a in arm_strs], dtype=int)

        # Deterministic Random benchmark matched on common PIDs
        rb_rng = np.random.default_rng(42 + len(outcome_vectors))
        if np.isfinite(dv_range):
            rb_vec = rb_rng.uniform(dv_min, dv_max, size=len(h_vec))
        else:
            rb_vec = rb_rng.uniform(float(np.min(h_vec)), float(np.max(h_vec)), size=len(h_vec))

        model_vecs: dict[str, np.ndarray] = {
            m: np.array([t_series_by_model[m][p] for p in ordered_pids], dtype=float)
            for m in non_rand_models
        }
        model_vecs["Random benchmark"] = rb_vec

        h_dec = decompose_variance(h_vec, arm_codes)
        outcome_vectors.append(
            {
                "study": study,
                "outcome": outcome,
                "dv_min": dv_min,
                "dv_max": dv_max,
                "dv_range": dv_range,
                "pids": ordered_pids,
                "sample_arms": pid_arms,
                "arm_codes": arm_codes,
                "human": h_vec,
                "models": model_vecs,
            }
        )

        per_m_stats: dict[str, dict[str, Any]] = {}
        for m in model_names:
            vec = model_vecs[m]
            st_vec = compute_vector_metrics_full(
                h_vec,
                vec,
                outcome=outcome,
                dv_min=dv_min,
                dv_max=dv_max,
            )
            t_dec = decompose_variance(vec, arm_codes)
            within_ratio = (
                t_dec["within_sd"] / h_dec["within_sd"]
                if np.isfinite(h_dec["within_sd"]) and h_dec["within_sd"] > 0
                else float("nan")
            )
            between_ratio = (
                t_dec["between_sd"] / h_dec["between_sd"]
                if np.isfinite(h_dec["between_sd"]) and h_dec["between_sd"] > 0
                else float("nan")
            )
            full_row = {
                "study": study,
                "outcome": outcome,
                "dv_min": dv_min,
                "dv_max": dv_max,
                "n_arms": len(unique_arms),
                **st_vec,
                "human_within_sd": h_dec["within_sd"],
                "human_between_sd": h_dec["between_sd"],
                "human_between_var_share": h_dec["between_var_share"],
                "twin_within_sd": t_dec["within_sd"],
                "twin_between_sd": t_dec["between_sd"],
                "twin_between_var_share": t_dec["between_var_share"],
                "within_sd_ratio": within_ratio,
                "between_sd_ratio": between_ratio,
            }
            per_m_stats[m] = full_row
            model_outcome_rows[m].append(full_row)

            if m in ("Qwen3.5-9B (Orig, T=0)", "Qwen3.5-9B (FT-64, T=0)", "GPT-4.1 (Fig. 18)", "Fine-tuned GPT-4.1 (T=0)"):
                var_decomp_rows.append({"model": m, **full_row})

        qo = per_m_stats["Qwen3.5-9B (Orig, T=0)"]
        qf = per_m_stats["Qwen3.5-9B (FT-64, T=0)"]
        g4_0 = per_m_stats["GPT-4.1 (Fig. 18)"]
        g4_0_ft = per_m_stats["Fine-tuned GPT-4.1 (T=0)"]
        g4_7 = per_m_stats["GPT-4.1"]
        g4_7_ft = per_m_stats["Fine-tuned GPT-4.1"]
        before_after_rows.append(
            {
                "study": study,
                "outcome": outcome,
                "dv_min": dv_min,
                "dv_max": dv_max,
                "paired_n": qo["paired_n"],
                "n_arms": len(unique_arms),
                "orig_succeeded_n": parse_telemetry["Qwen3.5-9B (Orig, T=0)"][study]["succeeded_n"],
                "ft_succeeded_n": parse_telemetry["Qwen3.5-9B (FT-64, T=0)"][study]["succeeded_n"],
                "human_mean": qo["human_mean"],
                "human_sd": qo["human_sd"],
                "human_within_sd": qo["human_within_sd"],
                "orig_mean": qo["twin_mean"],
                "orig_sd": qo["twin_sd"],
                "orig_sd_ratio": qo["sd_ratio"],
                "orig_within_sd_ratio": qo["within_sd_ratio"],
                "orig_pearson_r": qo["pearson_r"],
                "orig_mae": qo["mae"],
                "orig_accuracy": qo["accuracy"],
                "orig_glass_delta_abs": qo["glass_delta_abs"],
                "ft_mean": qf["twin_mean"],
                "ft_sd": qf["twin_sd"],
                "ft_sd_ratio": qf["sd_ratio"],
                "ft_within_sd_ratio": qf["within_sd_ratio"],
                "ft_pearson_r": qf["pearson_r"],
                "ft_mae": qf["mae"],
                "ft_accuracy": qf["accuracy"],
                "ft_glass_delta_abs": qf["glass_delta_abs"],
                "delta_sd_ratio": qf["sd_ratio"] - qo["sd_ratio"],
                "delta_within_sd_ratio": qf["within_sd_ratio"] - qo["within_sd_ratio"],
                "delta_pearson_r": qf["pearson_r"] - qo["pearson_r"],
                "delta_accuracy": qf["accuracy"] - qo["accuracy"],
                "gpt41_t0_sd_ratio": g4_0["sd_ratio"],
                "gpt41_t0_within_sd_ratio": g4_0["within_sd_ratio"],
                "gpt41_t0_r": g4_0["pearson_r"],
                "gpt41_t0_acc": g4_0["accuracy"],
                "ft_gpt41_t0_sd_ratio": g4_0_ft["sd_ratio"],
                "ft_gpt41_t0_within_sd_ratio": g4_0_ft["within_sd_ratio"],
                "ft_gpt41_t0_r": g4_0_ft["pearson_r"],
                "ft_gpt41_t0_acc": g4_0_ft["accuracy"],
                "gpt41_t07_sd_ratio": g4_7["sd_ratio"],
                "ft_gpt41_t07_sd_ratio": g4_7_ft["sd_ratio"],
                "deepseek_r1_sd_ratio": per_m_stats["DeepSeek-R1-0528"]["sd_ratio"],
                "gemini25_flash_sd_ratio": per_m_stats["Gemini 2.5 Flash"]["sd_ratio"],
                "gemini3_pro_sd_ratio": per_m_stats["Gemini 3 Pro"]["sd_ratio"],
                "gpt5_sd_ratio": per_m_stats["GPT-5"]["sd_ratio"],
            }
        )

    outcomes_df = pd.DataFrame(before_after_rows)
    outcomes_csv = out_dir / "before_after_outcomes.csv"
    outcomes_df.to_csv(outcomes_csv, index=False)

    var_df = pd.DataFrame(var_decomp_rows)
    var_csv = out_dir / "variance_decomposition.csv"
    var_df.to_csv(var_csv, index=False)

    boot_df, ci_lookup = run_paired_bootstrap(
        outcome_vectors=outcome_vectors,
        model_names=model_names,
        n_boot=n_boot,
        seed=42,
    )
    boot_csv = out_dir / "paired_bootstrap_cis.csv"
    boot_df.to_csv(boot_csv, index=False)

    # Summary table (Mini Figure 17)
    summary_rows: list[dict[str, Any]] = []
    for m in model_names:
        srow = _summarize_model_over_outcomes(model_outcome_rows[m], m)
        if m in parse_telemetry:
            succ_tot = sum(v["succeeded_n"] for v in parse_telemetry[m].values())
            tgt_tot = sum(v["target_n"] for v in parse_telemetry[m].values())
            srow["output_success_rate"] = succ_tot / max(1, tgt_tot)
        else:
            srow["output_success_rate"] = float("nan")
        for metric, ci_key in [("sd_ratio", "sd_ratio"), ("within_sd_ratio", "within_sd_ratio"), ("fisher_r", "fisher_r"), ("accuracy", "accuracy")]:
            lo, hi = ci_lookup[m][ci_key]
            srow[f"{metric}_ci95_low"] = lo
            srow[f"{metric}_ci95_high"] = hi
        summary_rows.append(srow)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = out_dir / "model_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    # Extremes & anomalies (largest |delta_sd_ratio| + extreme low/high FT SD ratios)
    low_ft = outcomes_df.sort_values("ft_sd_ratio", ascending=True).head(6).copy()
    low_ft.insert(0, "category", "lowest_ft_sd_ratio")
    high_ft = outcomes_df.sort_values("ft_sd_ratio", ascending=False).head(6).copy()
    high_ft.insert(0, "category", "highest_ft_sd_ratio")
    up_shift = outcomes_df.sort_values("delta_sd_ratio", ascending=False).head(6).copy()
    up_shift.insert(0, "category", "largest_sd_increase")
    down_shift = outcomes_df.sort_values("delta_sd_ratio", ascending=True).head(6).copy()
    down_shift.insert(0, "category", "largest_sd_decrease")
    extremes_df = pd.concat([low_ft, high_ft, up_shift, down_shift], ignore_index=True)
    extremes_csv = out_dir / "extremes_and_anomalies.csv"
    extremes_df.to_csv(extremes_csv, index=False)

    # Figures
    mini_fig_png = out_dir / "mini_figure17.png"
    _plot_mini_fig17(summary_df, ci_lookup, mini_fig_png)

    # Response distribution plots on key outcomes
    ov_map = {(ov["study"], ov["outcome"]): ov for ov in outcome_vectors}
    dist_payloads: list[tuple[str, dict[str, np.ndarray], tuple[float, float] | None]] = []
    plot_models = [
        "Human",
        "Qwen3.5-9B (Orig, T=0)",
        "Qwen3.5-9B (FT-64, T=0)",
        "GPT-4.1 (Fig. 18)",
        "Fine-tuned GPT-4.1 (T=0)",
    ]
    tf_ov = ov_map.get(("targeting_fairness", "fair1"))
    if tf_ov is not None:
        tf_arms = manifest["eval_studies"]["targeting_fairness"]["pid_arms"]
        seg_masks = {
            "Segment=1 (Broad Ad)": np.array([tf_arms[p] == "Segment=1" for p in tf_ov["pids"]]),
            "Segment=2 (Female-Only)": np.array([tf_arms[p] == "Segment=2" for p in tf_ov["pids"]]),
        }
        for s_lbl, mask in seg_masks.items():
            smap = {"Human": tf_ov["human"][mask]}
            for m in plot_models[1:]:
                smap[m] = tf_ov["models"][m][mask]
            dist_payloads.append((f"targeting_fairness / fair1\n({s_lbl}, n={int(mask.sum())})", smap, (1, 9)))

    for st_key, out_key, label_txt, rng_tup in [
        ("privacy", "PPV", "privacy / PPV (1-7)", (1, 7)),
        ("preference_redistribution", "Redistribution 1", "pref_redistribution / Redist 1 (1-5)", (1, 5)),
        ("hiring_algorithms", "job1_item1", "hiring_algorithms / job1_item1 (1-7)", (1, 7)),
        ("hiring_algorithms", "Q6", "hiring_algorithms / Q6 (1-5)", (1, 5)),
    ]:
        ov = ov_map.get((st_key, out_key))
        if ov is not None:
            smap = {"Human": ov["human"]}
            for m in plot_models[1:]:
                smap[m] = ov["models"][m]
            dist_payloads.append((f"{label_txt} (n={len(ov['human'])})", smap, rng_tup))

    dist_png = out_dir / "response_distributions.png"
    _plot_distributions(dist_payloads, dist_png)

    scatter_png = out_dir / "before_after_scatter.png"
    _plot_before_after_scatter(outcomes_df, scatter_png)

    # Save training & eval metadata
    train_summary_path = LLM_HOME / "models" / "adapters" / adapter_alias / "training_summary.json"
    train_summary = json.loads(train_summary_path.read_text(encoding="utf-8")) if train_summary_path.is_file() else {}
    smoke_path = out_dir / "smoke_test_log.json"
    smoke_summary = json.loads(smoke_path.read_text(encoding="utf-8")) if smoke_path.is_file() else {}

    meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "orig_run": orig_run,
        "ft_run": ft_run,
        "ft_jsonfmt_run": ft_jsonfmt_run,
        "adapter_alias": adapter_alias,
        "bootstrap_replicates": n_boot,
        "bootstrap_seed": 42,
        "parse_telemetry": parse_telemetry,
        "smoke_test_summary": smoke_summary,
        "training_summary": train_summary,
        "deliverables": {
            "before_after_outcomes": str(outcomes_csv.relative_to(root_resolved)),
            "model_summary": str(summary_csv.relative_to(root_resolved)),
            "paired_bootstrap_cis": str(boot_csv.relative_to(root_resolved)),
            "variance_decomposition": str(var_csv.relative_to(root_resolved)),
            "extremes_and_anomalies": str(extremes_csv.relative_to(root_resolved)),
            "mini_figure17": str(mini_fig_png.relative_to(root_resolved)),
            "response_distributions": str(dist_png.relative_to(root_resolved)),
            "before_after_scatter": str(scatter_png.relative_to(root_resolved)),
        },
    }
    meta_json = out_dir / "training_and_eval_metadata.json"
    meta_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "outcomes_csv": str(outcomes_csv),
        "summary_csv": str(summary_csv),
        "bootstrap_csv": str(boot_csv),
        "variance_csv": str(var_csv),
        "extremes_csv": str(extremes_csv),
        "metadata_json": str(meta_json),
        "summary": summary_rows,
        "parse_telemetry": parse_telemetry,
    }
