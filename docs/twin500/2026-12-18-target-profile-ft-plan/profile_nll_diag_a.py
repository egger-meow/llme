"""Diagnostic A: Teacher-forced Profile-NLL audit on eval_358 (seen_64 vs unseen)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LLM_HOME = Path("/home/cthou/NAS2/cthou/llm")
ROOT = Path(__file__).resolve().parents[3]


def _welch_ttest_and_mwu(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compute Welch's t-test and Mann-Whitney U test with pure-numpy fallback."""
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2:
        return {"welch_t": float("nan"), "welch_p": float("nan"), "mwu_u": float("nan"), "mwu_p": float("nan")}
    try:
        from scipy import stats  # type: ignore

        t_res = stats.ttest_ind(x, y, equal_var=False)
        u_res = stats.mannwhitneyu(x, y, alternative="two-sided")
        return {
            "welch_t": float(t_res.statistic),
            "welch_p": float(t_res.pvalue),
            "mwu_u": float(u_res.statistic),
            "mwu_p": float(u_res.pvalue),
        }
    except Exception:
        mx, my = float(x.mean()), float(y.mean())
        vx, vy = float(x.var(ddof=1)), float(y.var(ddof=1))
        nx, ny = len(x), len(y)
        se = math.sqrt(vx / nx + vy / ny)
        t_stat = (mx - my) / se if se > 0 else float("nan")
        # Normal approximation for p-value fallback
        welch_p = math.erfc(abs(t_stat) / math.sqrt(2.0)) if math.isfinite(t_stat) else float("nan")
        # Mann-Whitney U via rank sum
        combined = np.concatenate([x, y])
        order = np.argsort(combined, kind="mergesort")
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(combined) + 1, dtype=float)
        u1 = float(ranks[:nx].sum() - nx * (nx + 1) / 2.0)
        mu_u = nx * ny / 2.0
        sd_u = math.sqrt(nx * ny * (nx + ny + 1) / 12.0)
        z_u = (u1 - mu_u) / sd_u if sd_u > 0 else float("nan")
        mwu_p = math.erfc(abs(z_u) / math.sqrt(2.0)) if math.isfinite(z_u) else float("nan")
        return {"welch_t": t_stat, "welch_p": welch_p, "mwu_u": u1, "mwu_p": mwu_p}


def summarize_results(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Summarize NLL by (model, group, region) and test seen_64 vs unseen delta-NLL."""
    summary_rows: list[dict[str, Any]] = []
    for (model, group, region), sub in df.groupby(["model", "group", "region"], sort=False):
        tot_tok = int(sub["tokens"].sum())
        tot_nll = float(sub["nll_sum"].sum())
        summary_rows.append(
            {
                "section": "group_level",
                "model": model,
                "group": group,
                "region": region,
                "n_pids": len(sub),
                "total_tokens": tot_tok,
                "token_weighted_nll": tot_nll / tot_tok if tot_tok > 0 else float("nan"),
                "per_person_mean_nll": float(sub["mean_nll"].mean()),
                "per_person_sd_nll": float(sub["mean_nll"].std(ddof=1)) if len(sub) > 1 else float("nan"),
                "contrast": "",
                "seen_mean_delta": float("nan"),
                "unseen_mean_delta": float("nan"),
                "seen_minus_unseen_delta": float("nan"),
                "welch_t": float("nan"),
                "welch_p": float("nan"),
                "mwu_u": float("nan"),
                "mwu_p": float("nan"),
            }
        )

    contrasts = [
        ("FT-64-target - Base", "FT-64-target", "Base"),
        ("FT-64-disjoint - Base", "FT-64-disjoint", "Base"),
        ("FT-64-target - FT-64-disjoint", "FT-64-target", "FT-64-disjoint"),
    ]
    for region in ["answer", "nonanswer"]:
        reg_df = df[df["region"] == region]
        piv = reg_df.pivot(index=["pid", "group"], columns="model", values="mean_nll").reset_index()
        for cname, m_a, m_b in contrasts:
            if m_a not in piv.columns or m_b not in piv.columns:
                continue
            piv[cname] = piv[m_a] - piv[m_b]
            seen_vals = piv.loc[piv["group"] == "seen_64", cname].to_numpy(dtype=float)
            unseen_vals = piv.loc[piv["group"] == "unseen", cname].to_numpy(dtype=float)
            tests = _welch_ttest_and_mwu(seen_vals, unseen_vals)
            seen_mean = float(np.nanmean(seen_vals)) if len(seen_vals) else float("nan")
            unseen_mean = float(np.nanmean(unseen_vals)) if len(unseen_vals) else float("nan")
            summary_rows.append(
                {
                    "section": "paired_delta_test",
                    "model": f"{m_a} vs {m_b}",
                    "group": "seen_64 vs unseen",
                    "region": region,
                    "n_pids": len(seen_vals) + len(unseen_vals),
                    "total_tokens": 0,
                    "token_weighted_nll": float("nan"),
                    "per_person_mean_nll": float("nan"),
                    "per_person_sd_nll": float("nan"),
                    "contrast": cname,
                    "seen_mean_delta": seen_mean,
                    "unseen_mean_delta": unseen_mean,
                    "seen_minus_unseen_delta": seen_mean - unseen_mean,
                    **tests,
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = out_dir / "profile_nll_diag_a_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnostic A: Profile-NLL audit on eval_358")
    parser.add_argument("--eval-mode", choices=["stratified_128", "all_358"], default="stratified_128")
    parser.add_argument("--target-adapter", default="qwen3.5-9b-twin500-ft64-target-answer-only")
    parser.add_argument("--disjoint-adapter", default="qwen3.5-9b-twin500-ft64-answer-only")
    parser.add_argument("--jsonl", default=str(ROOT / "ref/twin500_sd/finetune/eval_358_full_compact.jsonl"))
    parser.add_argument(
        "--manifest",
        default=str(ROOT / "docs/twin500/2026-12-18-target-profile-ft-plan/target_split_manifest.json"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "docs/twin500/2026-12-18-target-profile-ft-plan"),
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    seen_set = set(manifest["train_64_target_pids"])
    strat_unseen_set = set(manifest["unseen_64_stratified_pids"])
    pid_meta = manifest["pid_metadata"]

    if args.eval_mode == "stratified_128":
        target_pids = seen_set | strat_unseen_set
    else:
        target_pids = set(manifest["eval_358_pids"])

    sys.path.insert(0, str(LLM_HOME / "bin"))
    from llm_finetune import FastLanguageModel, load_and_tokenize_jsonl  # type: ignore
    import torch
    from peft import PeftModel

    jsonl_path = Path(args.jsonl)
    row_pids = [json.loads(line)["pid"] for line in jsonl_path.open(encoding="utf-8")]
    keep_indices = [idx for idx, pid in enumerate(row_pids) if pid in target_pids]

    base, tok = FastLanguageModel.from_pretrained(
        model_name=str(LLM_HOME / "models/base/Qwen3.5-9B"),
        max_seq_length=70000,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        load_in_16bit=True,
        local_files_only=True,
    )

    os.environ.pop("TWIN500_ANSWER_ONLY", None)
    full_all, trunc_full = load_and_tokenize_jsonl(jsonl_path, tok, 70000)
    os.environ["TWIN500_ANSWER_ONLY"] = "1"
    ans_all, trunc_ans = load_and_tokenize_jsonl(jsonl_path, tok, 70000)
    full_trunc_n = trunc_full["truncated_n"] if isinstance(trunc_full, dict) else trunc_full
    ans_trunc_n = trunc_ans["truncated_n"] if isinstance(trunc_ans, dict) else trunc_ans
    assert full_trunc_n == 0 and ans_trunc_n == 0, f"Unexpected truncation: {trunc_full}, {trunc_ans}"

    selected_pairs = [(row_pids[i], full_all[i], ans_all[i]) for i in keep_indices]
    print(f"Loaded {len(selected_pairs)} personas for eval_mode={args.eval_mode}", flush=True)

    csv_path = out_dir / "profile_nll_diag_a.csv"
    rows: list[dict[str, Any]] = []
    wrapped = None

    model_specs = [
        ("Base", None),
        ("FT-64-disjoint", LLM_HOME / "models/adapters" / args.disjoint_adapter),
        ("FT-64-target", LLM_HOME / "models/adapters" / args.target_adapter),
    ]

    for m_idx, (model_name, adapter_path) in enumerate(model_specs):
        if m_idx == 0:
            model = base
        elif m_idx == 1:
            wrapped = PeftModel.from_pretrained(base, adapter_path, adapter_name="disjoint")
            wrapped.set_adapter("disjoint")
            model = wrapped.get_base_model()
        else:
            assert wrapped is not None
            wrapped.load_adapter(adapter_path, adapter_name="target")
            wrapped.set_adapter("target")
            model = wrapped.get_base_model()

        model.eval()
        with torch.inference_mode():
            for j, (pid, f, a) in enumerate(selected_pairs):
                assert f["input_ids"] == a["input_ids"]
                ids = torch.tensor([f["input_ids"]], device="cuda")
                h = model.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state[0, :-1]
                fm = torch.tensor(f["labels"][1:], device="cuda") != -100
                am = torch.tensor(a["labels"][1:], device="cuda") != -100
                group = "seen_64" if pid in seen_set else "unseen"
                n_studies = len(pid_meta[pid]["eval_studies"])
                for region, mask in [("answer", am), ("nonanswer", fm & ~am)]:
                    positions = mask.nonzero().flatten()
                    total_nll = 0.0
                    for pos in positions.split(128):
                        logits = model.get_output_embeddings()(h[pos]).float()
                        total_nll += torch.nn.functional.cross_entropy(
                            logits, ids[0, pos + 1], reduction="sum"
                        ).item()
                    n_tok = int(len(positions))
                    rows.append(
                        {
                            "model": model_name,
                            "pid": pid,
                            "group": group,
                            "n_eval_studies": n_studies,
                            "region": region,
                            "tokens": n_tok,
                            "nll_sum": total_nll,
                            "mean_nll": total_nll / n_tok if n_tok > 0 else float("nan"),
                        }
                    )
                del h
                if (j + 1) % 16 == 0 or (j + 1) == len(selected_pairs):
                    print(f"{model_name}: {j + 1}/{len(selected_pairs)}", flush=True)

        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    summary_df = summarize_results(pd.DataFrame(rows), out_dir)
    print("\n=== Diagnostic A Summary ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
