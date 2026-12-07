"""Deterministic zero-leakage train/val/eval splits and SFT dataset builder for Twin-2K-500."""

from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from .constants import (
    DEFAULT_QWEN_TOKENIZER_PATH,
    MEGA_STUDY_DATA_DIR,
    PERSONA_CHUNKS_DIR,
    REF_DIR,
    ROOT,
    RUNS_DIR,
    STUDIES,
    normalize_pid,
)
from .parse_and_impute import find_reference_csv_template
from .prompts import load_full_personas

FINETUNE_EVAL_STUDIES = [
    "targeting_fairness",
    "hiring_algorithms",
    "privacy",
    "preference_redistribution",
]

FINETUNE_SYSTEM_INSTRUCTION = (
    "You are an AI assistant. Your task is to answer the 'Survey Question'. "
    "Remain consistent with the persona's previous answers and stated traits. "
    "Answer the responses to the questions while accounting for human cognitive limitations, uncertainty, and biases.\n"
    "Follow all instructions provided for the new question carefully regarding the format of your answer."
)


def lossless_compact_persona(raw_text: str) -> str:
    """Losslessly compact Twin-2K-500 persona_text while keeping newline before every Answer:/question."""
    txt = raw_text.strip().replace("\r\n", "\n")
    txt = re.sub(r"\n[ \t]+", " ", txt)
    txt = re.sub(r"[ \t]{2,}", " ", txt)
    txt = txt.replace(" - ", "-")
    txt = re.sub(r"\n{2,}", "\n", txt)
    return txt


def mask_answers(compact_text: str) -> str:
    """Replace every line beginning with 'Answer:' with 'Answer: [Masked]'."""
    lines = compact_text.split("\n")
    out: list[str] = []
    for line in lines:
        if line.strip().startswith("Answer:"):
            out.append("Answer: [Masked]")
        else:
            out.append(line)
    return "\n".join(out)


def split_persona_into_question_chunks(compact_text: str, n_chunks: int = 3) -> list[str]:
    """Split compact_text strictly at 'Answer:' line boundaries into n_chunks balanced segments."""
    if n_chunks <= 1:
        return [compact_text]
    lines = compact_text.split("\n")
    blocks: list[str] = []
    cur: list[str] = []
    for line in lines:
        cur.append(line)
        if line.strip().startswith("Answer:"):
            blocks.append("\n".join(cur))
            cur = []
    if cur:
        if blocks:
            blocks[-1] = blocks[-1] + "\n" + "\n".join(cur)
        else:
            blocks.append("\n".join(cur))

    total_chars = sum(len(b) for b in blocks)
    target = total_chars / n_chunks
    chunks: list[list[str]] = [[] for _ in range(n_chunks)]
    chunk_idx = 0
    acc_chars = 0
    for b_idx, blk in enumerate(blocks):
        remaining_blocks = len(blocks) - b_idx
        remaining_chunks = n_chunks - chunk_idx
        chunks[chunk_idx].append(blk)
        acc_chars += len(blk)
        if chunk_idx < n_chunks - 1 and acc_chars >= (chunk_idx + 1) * target and remaining_blocks >= remaining_chunks:
            chunk_idx += 1
    return ["\n".join(c) for c in chunks if c]


def _largest_remainder_counts(group_counts: dict[str, int], total_target: int) -> dict[str, int]:
    total = sum(group_counts.values())
    raw = {k: (v / total) * total_target for k, v in group_counts.items()}
    floored = {k: int(val) for k, val in raw.items()}
    remainder = total_target - sum(floored.values())
    order = sorted(group_counts.keys(), key=lambda k: (-(raw[k] - floored[k]), k))
    for k in order[:remainder]:
        floored[k] += 1
    return floored


def _load_cached_pids(run_name: str, study: str) -> set[str]:
    db_path = RUNS_DIR / run_name / study / "records.sqlite"
    if not db_path.is_file():
        return set()
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("SELECT pid FROM responses WHERE status IN ('strict', 'repaired')").fetchall()
        return {str(r[0]) for r in rows}
    finally:
        conn.close()


def _extract_sex_age_stratum(persona_text: str) -> str:
    sex = "UNK"
    age = "UNK"
    lines = persona_text.splitlines()
    for i, line in enumerate(lines):
        if "sex that you were assigned at birth" in line:
            for j in range(i + 1, min(i + 8, len(lines))):
                if lines[j].strip().startswith("Answer:"):
                    sex = lines[j].split("Answer:", 1)[1].strip()[:12]
                    break
        elif "How old are you?" in line:
            for j in range(i + 1, min(i + 10, len(lines))):
                if lines[j].strip().startswith("Answer:"):
                    age = lines[j].split("Answer:", 1)[1].strip()[:12]
                    break
    return f"{sex}|{age}"


def _load_clean_ref_csv(study: str) -> pd.DataFrame:
    tmpl = find_reference_csv_template(study)
    ref = pd.read_csv(tmpl)
    keep_idx: list[int] = []
    pids: list[str] = []
    for idx, val in ref["TWIN_ID"].items():
        try:
            pid = normalize_pid(val)
        except ValueError:
            continue
        keep_idx.append(int(idx))
        pids.append(pid)
    clean = ref.loc[keep_idx].copy()
    clean["pid"] = pids
    return clean


def build_splits(
    seed: int = 42,
    n_train: int = 64,
    n_val: int = 8,
    n_eval_per_study: int = 100,
    baseline_run: str = "qwen35-9b-t0-nothink",
) -> dict[str, Any]:
    """Create disjoint train/val/eval splits and stratified 100-PID cohorts for the 4 eval studies."""
    rng = random.Random(seed)

    # 1. All 2,058 Twin-2K-500 PIDs + all 1,788 Mega-Study PIDs
    personas = load_full_personas()
    all_persona_pids = set(personas.keys())

    all_megastudy_pids: set[str] = set()
    for study in STUDIES:
        pq = pd.read_parquet(MEGA_STUDY_DATA_DIR / f"{study}-00000-of-00001.parquet", columns=["PID"])
        all_megastudy_pids.update(pq["PID"].map(normalize_pid))

    zero_overlap_pool = sorted(
        all_persona_pids - all_megastudy_pids,
        key=lambda p: (int(p) if p.isdigit() else 10**9, p),
    )
    if len(zero_overlap_pool) < n_train + n_val:
        raise RuntimeError(
            f"Only {len(zero_overlap_pool)} zero-overlap PIDs available, need {n_train + n_val}."
        )

    shuffled_pool = list(zero_overlap_pool)
    rng.shuffle(shuffled_pool)
    train_pids = sorted(shuffled_pool[:n_train], key=lambda p: (int(p) if p.isdigit() else 10**9, p))
    val_pids = sorted(
        shuffled_pool[n_train : n_train + n_val],
        key=lambda p: (int(p) if p.isdigit() else 10**9, p),
    )

    # 2. Stratified 100-PID evaluation splits across the 4 studies
    eval_studies: dict[str, Any] = {}
    for study in FINETUNE_EVAL_STUDIES:
        pq = pd.read_parquet(MEGA_STUDY_DATA_DIR / f"{study}-00000-of-00001.parquet")
        pq["pid"] = pq["PID"].map(normalize_pid)
        cached_pids = _load_cached_pids(baseline_run, study)

        pid_to_arm: dict[str, str] = {}
        if study == "targeting_fairness":
            for row in pq.itertuples(index=False):
                pid = str(row.pid)
                ed = json.loads(str(row.survey_json_with_human_response)).get("EmbeddedData") or {}
                pid_to_arm[pid] = f"Segment={ed.get('Segment', 'NA')}"
        elif study == "privacy":
            for row in pq.itertuples(index=False):
                pid = str(row.pid)
                ed = json.loads(str(row.survey_json_with_human_response)).get("EmbeddedData") or {}
                pid_to_arm[pid] = f"Group={ed.get('Group', 'NA')}"
        elif study == "hiring_algorithms":
            ref = _load_clean_ref_csv(study)
            algo_map = dict(zip(ref["pid"], pd.to_numeric(ref["FL_7_DO_AlgorithmicHiring"], errors="coerce").fillna(0).astype(int)))
            for pid in pq["pid"]:
                pid_to_arm[pid] = "AlgorithmicHiring" if algo_map.get(pid, 0) == 1 else "HiringTeam"
        elif study == "preference_redistribution":
            ref = _load_clean_ref_csv(study)
            dur = pd.to_numeric(ref["Duration (in seconds)"], errors="coerce")
            med = float(dur.median())
            qc_df = ref[(dur >= 0.5 * med) & (ref["ATTENTION_CHECK"] == "Don\u2019t know")].copy()
            qc_pids = set(qc_df["pid"])
            dur_by_pid = dict(zip(qc_df["pid"], pd.to_numeric(qc_df["Duration (in seconds)"], errors="coerce")))
            for pid in pq["pid"]:
                if pid in qc_pids:
                    pid_to_arm[pid] = _extract_sex_age_stratum(personas[pid])

        by_arm: dict[str, list[str]] = {}
        for pid, arm in pid_to_arm.items():
            by_arm.setdefault(arm, []).append(pid)
        pop_counts = {arm: len(pids) for arm, pids in by_arm.items()}
        quotas = _largest_remainder_counts(pop_counts, n_eval_per_study)

        selected_pids: list[str] = []
        selected_arms: dict[str, str] = {}
        for arm in sorted(by_arm.keys()):
            arm_pids = sorted(by_arm[arm], key=lambda p: (int(p) if p.isdigit() else 10**9, p))
            rng.shuffle(arm_pids)
            chosen = arm_pids[: quotas[arm]]
            selected_pids.extend(chosen)
            for p in chosen:
                selected_arms[p] = arm

        selected_pids = sorted(selected_pids, key=lambda p: (int(p) if p.isdigit() else 10**9, p))
        assert len(selected_pids) == n_eval_per_study

        # Verify preference_redistribution standalone 100-PID median duration filter passes 100/100;
        # swap any borderline PID within the same sex|age stratum if subset median shifts slightly upward.
        if study == "preference_redistribution":
            for _ in range(10):
                sub_durs = pd.Series([dur_by_pid[p] for p in selected_pids], dtype=float)
                sub_med = float(sub_durs.median())
                failing = [p for p in selected_pids if dur_by_pid[p] < 0.5 * sub_med]
                if not failing:
                    break
                chosen_set = set(selected_pids)
                for fp in failing:
                    arm = selected_arms[fp]
                    candidates = [
                        p
                        for p in sorted(by_arm[arm], key=lambda x: (int(x) if x.isdigit() else 10**9, x))
                        if p not in chosen_set and dur_by_pid[p] >= 0.5 * sub_med
                    ]
                    if not candidates:
                        raise RuntimeError(f"No replacement in stratum {arm} for borderline PID {fp}")
                    rng.shuffle(candidates)
                    rep = candidates[0]
                    selected_pids.remove(fp)
                    del selected_arms[fp]
                    chosen_set.remove(fp)
                    selected_pids.append(rep)
                    selected_arms[rep] = arm
                    chosen_set.add(rep)
                selected_pids = sorted(selected_pids, key=lambda p: (int(p) if p.isdigit() else 10**9, p))
            sub_durs = pd.Series([dur_by_pid[p] for p in selected_pids], dtype=float)
            sub_med = float(sub_durs.median())
            failing = [p for p in selected_pids if dur_by_pid[p] < 0.5 * sub_med]
            if failing:
                raise RuntimeError(f"Selected preference_redistribution subset failed standalone 0.5*median filter: {failing}")

        arm_pop_summary = {
            arm: {
                "population_n": pop_counts[arm],
                "population_pct": round(100.0 * pop_counts[arm] / sum(pop_counts.values()), 2),
                "sample_n": quotas[arm],
                "sample_cached_qwen_n": sum(1 for p in selected_pids if selected_arms[p] == arm and p in cached_pids),
            }
            for arm in sorted(pop_counts.keys())
        }
        eval_studies[study] = {
            "total_population_n": len(pq),
            "eligible_pool_n": len(pid_to_arm),
            "sample_n": len(selected_pids),
            "cached_qwen_orig_n": sum(1 for p in selected_pids if p in cached_pids),
            "pending_qwen_orig_n": sum(1 for p in selected_pids if p not in cached_pids),
            "pids": selected_pids,
            "pid_arms": selected_arms,
            "strata_summary": arm_pop_summary,
        }

    # Strict zero-leakage assertions
    eval_union = {p for info in eval_studies.values() for p in info["pids"]}
    assert not (set(train_pids) & eval_union), "Leakage: train_pids overlap eval_pids!"
    assert not (set(val_pids) & eval_union), "Leakage: val_pids overlap eval_pids!"
    assert not (set(train_pids) & all_megastudy_pids), "Leakage: train_pids overlap Mega-Study!"
    assert not (set(val_pids) & all_megastudy_pids), "Leakage: val_pids overlap Mega-Study!"
    assert not (set(train_pids) & set(val_pids)), "Overlap between train and val PIDs!"

    return {
        "seed": seed,
        "baseline_run": baseline_run,
        "total_persona_pids": len(all_persona_pids),
        "total_megastudy_pids": len(all_megastudy_pids),
        "zero_overlap_pool_n": len(zero_overlap_pool),
        "train_n": len(train_pids),
        "val_n": len(val_pids),
        "train_pids": train_pids,
        "val_pids": val_pids,
        "eval_studies": eval_studies,
    }


def build_sft_examples(
    pids: list[str],
    personas: dict[str, str],
    mode: str = "full_compact",
) -> list[dict[str, Any]]:
    """Convert PIDs into SFT chat JSONL entries ({pid, chunk_id, messages})."""
    if mode not in ("full_compact", "wave_chunks"):
        raise ValueError(f"Unsupported SFT mode: {mode}")

    entries: list[dict[str, Any]] = []
    for pid in pids:
        compact = lossless_compact_persona(personas[pid])
        parts = [compact] if mode == "full_compact" else split_persona_into_question_chunks(compact, n_chunks=3)
        for idx, part in enumerate(parts):
            masked = mask_answers(part)
            n_asst = part.count("\nAnswer:") + (1 if part.startswith("Answer:") else 0)
            n_mask = masked.count("\nAnswer: [Masked]") + (1 if masked.startswith("Answer: [Masked]") else 0)
            if n_asst != n_mask or n_asst == 0:
                raise RuntimeError(f"Answer/Mask count mismatch for PID {pid} chunk {idx}: {n_asst} vs {n_mask}")
            entries.append(
                {
                    "pid": pid,
                    "chunk_index": idx,
                    "n_chunks": len(parts),
                    "n_answers": n_asst,
                    "messages": [
                        {"role": "system", "content": FINETUNE_SYSTEM_INSTRUCTION},
                        {"role": "user", "content": masked},
                        {"role": "assistant", "content": part},
                    ],
                }
            )
    return entries


def prepare_finetune_bundle(
    manifest_out: Path | None = None,
    out_dir: Path | None = None,
    seed: int = 42,
    n_train: int = 64,
    n_val: int = 8,
    n_eval_per_study: int = 100,
    count_tokens: bool = True,
) -> dict[str, Any]:
    """Generate split_manifest.json (non-PII) and full_compact + wave_chunks JSONL datasets under ref/."""
    from transformers import AutoTokenizer

    personas = load_full_personas()
    manifest = build_splits(
        seed=seed,
        n_train=n_train,
        n_val=n_val,
        n_eval_per_study=n_eval_per_study,
    )

    ft_dir = out_dir or (REF_DIR / "finetune")
    ft_dir.mkdir(parents=True, exist_ok=True)
    m_path = manifest_out or (ROOT / "docs" / "twin500" / "2026-12-07-finetune" / "split_manifest.json")
    m_path.parent.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(DEFAULT_QWEN_TOKENIZER_PATH), local_files_only=True) if count_tokens else None

    datasets_info: dict[str, Any] = {}
    for mode, train_name, val_name in [
        ("full_compact", "train_64_full_compact.jsonl", "val_8_full_compact.jsonl"),
        ("wave_chunks", "train_64_wave_chunks.jsonl", "val_8_wave_chunks.jsonl"),
    ]:
        train_entries = build_sft_examples(manifest["train_pids"], personas, mode=mode)
        val_entries = build_sft_examples(manifest["val_pids"], personas, mode=mode)
        train_path = ft_dir / train_name
        val_path = ft_dir / val_name
        train_path.write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in train_entries),
            encoding="utf-8",
        )
        val_path.write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in val_entries),
            encoding="utf-8",
        )

        tok_stats: dict[str, Any] = {}
        if tok is not None:
            full_lens = []
            asst_lens = []
            for entry in train_entries + val_entries:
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
            tok_stats = {
                "seq_tokens_min": min(full_lens),
                "seq_tokens_mean": round(sum(full_lens) / len(full_lens), 1),
                "seq_tokens_max": max(full_lens),
                "completion_tokens_min": min(asst_lens),
                "completion_tokens_mean": round(sum(asst_lens) / len(asst_lens), 1),
                "completion_tokens_max": max(asst_lens),
            }

        datasets_info[mode] = {
            "train_jsonl": str(train_path.relative_to(ROOT)) if train_path.is_relative_to(ROOT) else str(train_path),
            "val_jsonl": str(val_path.relative_to(ROOT)) if val_path.is_relative_to(ROOT) else str(val_path),
            "train_examples": len(train_entries),
            "val_examples": len(val_entries),
            "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
            "val_sha256": hashlib.sha256(val_path.read_bytes()).hexdigest(),
            **tok_stats,
        }

    manifest["sft_datasets"] = datasets_info
    m_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"manifest_path": str(m_path), "manifest": manifest}
