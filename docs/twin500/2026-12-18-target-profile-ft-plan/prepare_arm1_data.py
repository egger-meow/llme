"""Build Arm 1 (FT-64-target) and eval_358 SFT datasets + manifest (CPU-only, zero leakage)."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from twin500_sd.constants import DEFAULT_QWEN_TOKENIZER_PATH, REF_DIR, ROOT
from twin500_sd.finetune_data import (
    FINETUNE_EVAL_STUDIES,
    _largest_remainder_counts,
    build_sft_examples,
)
from twin500_sd.prompts import load_full_personas


def _pid_sort_key(pid: str) -> tuple[int, str]:
    return (int(pid) if pid.isdigit() else 10**9, pid)


def _sample_stratified_cohort(
    eval_studies: dict[str, Any],
    per_study_n: int,
    excluded_pids: set[str],
    rng: random.Random,
) -> tuple[list[str], dict[str, str]]:
    """Sample `per_study_n` unique PIDs per study in FINETUNE_EVAL_STUDIES order."""
    chosen: list[str] = []
    chosen_set: set[str] = set(excluded_pids)
    primary_study: dict[str, str] = {}

    for study in FINETUNE_EVAL_STUDIES:
        cohort = eval_studies[study]
        arm_to_cands: dict[str, list[str]] = {}
        for pid in cohort["pids"]:
            if pid in chosen_set:
                continue
            arm = cohort["pid_arms"][pid]
            arm_to_cands.setdefault(arm, []).append(pid)

        pop_counts = {arm: len(cands) for arm, cands in arm_to_cands.items()}
        if sum(pop_counts.values()) < per_study_n:
            raise RuntimeError(
                f"Not enough remaining candidates in {study}: {sum(pop_counts.values())} < {per_study_n}"
            )
        quotas = _largest_remainder_counts(pop_counts, per_study_n)

        for arm in sorted(arm_to_cands.keys()):
            cands = sorted(arm_to_cands[arm], key=_pid_sort_key)
            rng.shuffle(cands)
            picked = cands[: quotas[arm]]
            for p in picked:
                chosen.append(p)
                chosen_set.add(p)
                primary_study[p] = study

    return sorted(chosen, key=_pid_sort_key), primary_study


def _count_tokens_for_entries(
    entries: list[dict[str, Any]],
    tok: AutoTokenizer,
) -> dict[str, Any]:
    """Compute sequence and completion token length stats with enable_thinking=False."""
    full_lens: list[int] = []
    asst_lens: list[int] = []
    for entry in entries:
        rendered = tok.apply_chat_template(
            entry["messages"],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        prompt_only = tok.apply_chat_template(
            entry["messages"][:2],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full_n = len(tok.encode(rendered, add_special_tokens=False))
        prompt_n = len(tok.encode(prompt_only, add_special_tokens=False))
        full_lens.append(full_n)
        asst_lens.append(full_n - prompt_n)

    return {
        "seq_tokens_min": min(full_lens),
        "seq_tokens_mean": round(sum(full_lens) / len(full_lens), 1),
        "seq_tokens_max": max(full_lens),
        "completion_tokens_min": min(asst_lens),
        "completion_tokens_mean": round(sum(asst_lens) / len(asst_lens), 1),
        "completion_tokens_max": max(asst_lens),
    }


def main() -> None:
    plan_dir = Path(__file__).resolve().parent
    src_manifest_path = ROOT / "docs" / "twin500" / "2026-12-07-finetune" / "split_manifest.json"
    manifest = json.loads(src_manifest_path.read_text(encoding="utf-8"))
    eval_studies = manifest["eval_studies"]

    eval_358_pids = sorted(
        {p for info in eval_studies.values() for p in info["pids"]},
        key=_pid_sort_key,
    )
    assert len(eval_358_pids) == 358, f"Expected 358 unique eval PIDs, got {len(eval_358_pids)}"

    rng = random.Random(42)
    train_64_target_pids, train_primary_study = _sample_stratified_cohort(
        eval_studies=eval_studies,
        per_study_n=16,
        excluded_pids=set(),
        rng=rng,
    )
    unseen_64_stratified_pids, unseen_primary_study = _sample_stratified_cohort(
        eval_studies=eval_studies,
        per_study_n=16,
        excluded_pids=set(train_64_target_pids),
        rng=rng,
    )
    unseen_294_eval_pids = sorted(
        set(eval_358_pids) - set(train_64_target_pids),
        key=_pid_sort_key,
    )

    # Strict assertions
    assert len(train_64_target_pids) == 64 and len(set(train_64_target_pids)) == 64
    assert len(unseen_64_stratified_pids) == 64 and len(set(unseen_64_stratified_pids)) == 64
    assert set(train_64_target_pids) < set(eval_358_pids)
    assert len(unseen_294_eval_pids) == 294
    assert set(train_64_target_pids).isdisjoint(set(manifest["train_pids"]))
    assert set(train_64_target_pids).isdisjoint(set(manifest["val_pids"]))
    assert set(unseen_64_stratified_pids).isdisjoint(set(train_64_target_pids))
    assert set(unseen_64_stratified_pids) < set(unseen_294_eval_pids)

    personas = load_full_personas()
    train_entries = build_sft_examples(train_64_target_pids, personas, mode="full_compact")
    eval_entries = build_sft_examples(eval_358_pids, personas, mode="full_compact")

    ft_dir = REF_DIR / "finetune"
    ft_dir.mkdir(parents=True, exist_ok=True)
    train_path = ft_dir / "train_64_target_full_compact.jsonl"
    eval_path = ft_dir / "eval_358_full_compact.jsonl"

    train_path.write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in train_entries),
        encoding="utf-8",
    )
    eval_path.write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in eval_entries),
        encoding="utf-8",
    )

    tok = AutoTokenizer.from_pretrained(str(DEFAULT_QWEN_TOKENIZER_PATH), local_files_only=True)
    train_tok_stats = _count_tokens_for_entries(train_entries, tok)
    eval_tok_stats = _count_tokens_for_entries(eval_entries, tok)

    assert train_tok_stats["seq_tokens_max"] <= 70000, (
        f"train seq_tokens_max {train_tok_stats['seq_tokens_max']} > 70000"
    )
    assert eval_tok_stats["seq_tokens_max"] <= 70000, (
        f"eval seq_tokens_max {eval_tok_stats['seq_tokens_max']} > 70000"
    )

    train_set = set(train_64_target_pids)
    unseen_64_set = set(unseen_64_stratified_pids)

    per_study_seen_summary: dict[str, Any] = {}
    for study in FINETUNE_EVAL_STUDIES:
        cohort = eval_studies[study]
        pids_100 = cohort["pids"]
        seen_pids = [p for p in pids_100 if p in train_set]
        unseen_pids = [p for p in pids_100 if p not in train_set]
        arm_breakdown: dict[str, dict[str, int]] = {}
        seen_by_arm = Counter(cohort["pid_arms"][p] for p in seen_pids)
        unseen_by_arm = Counter(cohort["pid_arms"][p] for p in unseen_pids)
        for arm in sorted(cohort["strata_summary"].keys()):
            arm_breakdown[arm] = {
                "total_n": cohort["strata_summary"][arm]["sample_n"],
                "seen_n": seen_by_arm.get(arm, 0),
                "unseen_n": unseen_by_arm.get(arm, 0),
            }
        per_study_seen_summary[study] = {
            "total_n": len(pids_100),
            "seen_n": len(seen_pids),
            "unseen_n": len(unseen_pids),
            "arm_breakdown": arm_breakdown,
        }

    pid_metadata: dict[str, Any] = {}
    for pid in eval_358_pids:
        studies_for_pid = [s for s in FINETUNE_EVAL_STUDIES if pid in eval_studies[s]["pid_arms"]]
        arms_by_study = {s: eval_studies[s]["pid_arms"][pid] for s in studies_for_pid}
        pid_metadata[pid] = {
            "in_train_64_target": pid in train_set,
            "in_unseen_64_stratified": pid in unseen_64_set,
            "primary_sample_study": train_primary_study.get(pid) or unseen_primary_study.get(pid),
            "eval_studies": studies_for_pid,
            "arms_by_study": arms_by_study,
        }

    out_manifest = {
        "seed": 42,
        "source_manifest": str(src_manifest_path.relative_to(ROOT)),
        "train_64_target_pids": train_64_target_pids,
        "unseen_64_stratified_pids": unseen_64_stratified_pids,
        "unseen_294_eval_pids": unseen_294_eval_pids,
        "eval_358_pids": eval_358_pids,
        "per_study_seen_summary": per_study_seen_summary,
        "pid_metadata": pid_metadata,
        "datasets": {
            "train_64_target_full_compact": {
                "path": str(train_path.relative_to(ROOT)),
                "rows": len(train_entries),
                "sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
                **train_tok_stats,
            },
            "eval_358_full_compact": {
                "path": str(eval_path.relative_to(ROOT)),
                "rows": len(eval_entries),
                "sha256": hashlib.sha256(eval_path.read_bytes()).hexdigest(),
                **eval_tok_stats,
            },
        },
    }

    out_manifest_path = plan_dir / "target_split_manifest.json"
    out_manifest_path.write_text(json.dumps(out_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== Arm 1 Dataset & Manifest Summary ===")
    print(f"train_64_target_pids: {len(train_64_target_pids)}")
    print(f"unseen_64_stratified_pids: {len(unseen_64_stratified_pids)}")
    print(f"unseen_294_eval_pids: {len(unseen_294_eval_pids)}")
    print(f"eval_358_pids: {len(eval_358_pids)}")
    for study, info in per_study_seen_summary.items():
        print(f"  {study}: seen={info['seen_n']}/{info['total_n']}, unseen={info['unseen_n']}")
    print(
        f"train_64_target_full_compact.jsonl: {len(train_entries)} rows, "
        f"{train_path.stat().st_size / 1e6:.2f} MB, "
        f"seq_tokens=[{train_tok_stats['seq_tokens_min']}, {train_tok_stats['seq_tokens_mean']}, {train_tok_stats['seq_tokens_max']}]"
    )
    print(
        f"eval_358_full_compact.jsonl: {len(eval_entries)} rows, "
        f"{eval_path.stat().st_size / 1e6:.2f} MB, "
        f"seq_tokens=[{eval_tok_stats['seq_tokens_min']}, {eval_tok_stats['seq_tokens_mean']}, {eval_tok_stats['seq_tokens_max']}]"
    )
    print(f"Manifest saved: {out_manifest_path}")


if __name__ == "__main__":
    main()
