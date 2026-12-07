"""Prompt assembly, anti-leakage dataset loading, and cached parallel Qwen tokenizer counting."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .constants import (
    DEFAULT_QWEN_TOKENIZER_PATH,
    MEGA_STUDY_DATA_DIR,
    PERSONA_CHUNK_FILES,
    PERSONA_CHUNKS_DIR,
    REF_DIR,
    UPSTREAM_DIR,
    normalize_pid,
)


@dataclass(frozen=True)
class StudyConfig:
    study: str
    system_instruction: str
    persona_prompt_header: str
    persona_question_prompt_separator: str
    temperature: float
    max_tokens: int
    include_reasoning: bool
    yaml_path: Path


@dataclass(frozen=True)
class PromptRecord:
    pid: str
    raw_pid: str
    study: str
    system_prompt: str
    user_prompt: str
    input_sha256: str
    condition_json: str
    question_keys: list[str]
    survey_json_raw: str


def load_study_config(study: str, prompt_variant: str = "default") -> StudyConfig:
    if prompt_variant == "default":
        yaml_path = UPSTREAM_DIR / "configs" / study / f"{study}_deepseek.yaml"
        if not yaml_path.is_file():
            yaml_path = UPSTREAM_DIR / "configs" / study / f"{study}.yaml"
    elif prompt_variant == "ft_json_reminder":
        yaml_path = UPSTREAM_DIR / "configs" / study / f"{study}_full_persona_fine_tuned_temperature_0.yaml"
        if not yaml_path.is_file():
            yaml_path = UPSTREAM_DIR / "configs" / study / f"{study}_full_persona_fine_tuned_temperature_7_jsonforced.yaml"
    else:
        raise ValueError(f"Unsupported prompt_variant: {prompt_variant}")
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Study config YAML not found for '{study}' in {UPSTREAM_DIR / 'configs' / study}")

    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    ts = cfg["text_simulation"]
    q_cfg = ts.get("questions_to_texts", {})
    inp_cfg = ts.get("create_text_simulation_input", {})
    llm_cfg = ts.get("LLM_simulation", {})
    model_cfg = llm_cfg.get("LLM_config", {})

    return StudyConfig(
        study=study,
        system_instruction=str(llm_cfg["system_instruction"]).strip(),
        persona_prompt_header=str(inp_cfg["persona_prompt_header"]).rstrip("\n"),
        persona_question_prompt_separator=str(inp_cfg["persona_question_prompt_separator"]).rstrip("\n"),
        temperature=float(model_cfg.get("temperature", 0.0)),
        max_tokens=int(model_cfg.get("max_tokens", 16384)),
        include_reasoning=bool(q_cfg.get("include_reasoning", False)),
        yaml_path=yaml_path,
    )


def load_full_personas() -> dict[str, str]:
    """Load all full_persona texts keyed by normalized PID."""
    personas: dict[str, str] = {}
    for rel in PERSONA_CHUNK_FILES:
        chunk_path = PERSONA_CHUNKS_DIR / Path(rel).name
        if not chunk_path.is_file():
            raise FileNotFoundError(f"Missing persona chunk: {chunk_path}. Run `fetch` first.")
        df = pd.read_parquet(chunk_path, columns=["pid", "persona_text"])
        for pid_val, text in zip(df["pid"].tolist(), df["persona_text"].tolist()):
            norm = normalize_pid(pid_val)
            personas[norm] = str(text)
    return personas


def extract_non_answer_metadata(survey_json_str: str, survey_text: str) -> tuple[dict[str, Any], list[str]]:
    """Extract only EmbeddedData conditions and Q1..Qk keys (never reading human Answers)."""
    sj = json.loads(survey_json_str)
    embedded = sj.get("EmbeddedData") or {}
    q_keys: list[str] = []
    for line in survey_text.splitlines():
        s = line.strip()
        if s.endswith(":") and s[:-1].startswith("Q") and s[1:-1].isdigit():
            q_keys.append(s[:-1])
    return embedded, q_keys


def assemble_user_prompt(
    persona_header: str,
    persona_text: str,
    separator: str,
    survey_text: str,
) -> str:
    return (
        f"{persona_header.rstrip()}\n\n"
        f"{persona_text.strip()}\n\n"
        f"{separator.rstrip()}\n\n"
        f"{survey_text.strip()}"
    )


def compute_prompt_hash(system_prompt: str, user_prompt: str) -> str:
    payload = json.dumps({"system": system_prompt, "user": user_prompt}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_study_prompts(
    study: str,
    personas: dict[str, str] | None = None,
    prompt_variant: str = "default",
) -> tuple[StudyConfig, list[PromptRecord]]:
    cfg = load_study_config(study, prompt_variant=prompt_variant)
    parquet_path = MEGA_STUDY_DATA_DIR / f"{study}-00000-of-00001.parquet"
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Missing study parquet: {parquet_path}. Run `fetch --study {study}` first.")

    if personas is None:
        personas = load_full_personas()

    df = pd.read_parquet(parquet_path)
    records: list[PromptRecord] = []
    missing_pids: list[str] = []

    for row in df.itertuples(index=False):
        raw_pid = str(row.PID)
        pid = normalize_pid(raw_pid)
        if pid not in personas:
            missing_pids.append(raw_pid)
            continue
        survey_text = str(row.survey_text)
        survey_json_raw = str(row.survey_json_with_human_response)
        embedded, q_keys = extract_non_answer_metadata(survey_json_raw, survey_text)
        user_prompt = assemble_user_prompt(
            cfg.persona_prompt_header,
            personas[pid],
            cfg.persona_question_prompt_separator,
            survey_text,
        )
        records.append(
            PromptRecord(
                pid=pid,
                raw_pid=raw_pid,
                study=study,
                system_prompt=cfg.system_instruction,
                user_prompt=user_prompt,
                input_sha256=compute_prompt_hash(cfg.system_instruction, user_prompt),
                condition_json=json.dumps(embedded, ensure_ascii=False, sort_keys=True),
                question_keys=q_keys,
                survey_json_raw=survey_json_raw,
            )
        )

    if missing_pids:
        raise KeyError(
            f"Study '{study}' has {len(missing_pids)} PIDs missing from full_persona: {missing_pids[:10]}"
        )

    return cfg, records


_WORKER_TOKENIZER = None
_WORKER_THINKING = False


def _init_tok_worker(tokenizer_path: str, enable_thinking: bool) -> None:
    global _WORKER_TOKENIZER, _WORKER_THINKING
    from transformers import AutoTokenizer

    _WORKER_TOKENIZER = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    _WORKER_THINKING = enable_thinking


def _count_one_tok_worker(item: tuple[str, str, str]) -> tuple[str, int]:
    h, sys_p, usr_p = item
    messages = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": usr_p},
    ]
    try:
        ids = _WORKER_TOKENIZER.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=_WORKER_THINKING,
        )
    except TypeError:
        ids = _WORKER_TOKENIZER.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
    if hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    elif isinstance(ids, dict) and "input_ids" in ids:
        ids = ids["input_ids"]
    return h, len(ids)


def count_chat_tokens(
    records: list[PromptRecord],
    tokenizer_path: Path = DEFAULT_QWEN_TOKENIZER_PATH,
    enable_thinking: bool = False,
    workers: int = 8,
) -> list[int]:
    """Count exact Qwen chat-template prompt tokens with SQLite caching + parallel workers."""
    cache_db = REF_DIR / "cache" / "token_counts.sqlite"
    cache_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(cache_db))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS token_counts (
                input_sha256 TEXT NOT NULL,
                enable_thinking INTEGER NOT NULL,
                tokens INTEGER NOT NULL,
                PRIMARY KEY (input_sha256, enable_thinking)
            )
            """
        )
        conn.commit()
        think_flag = 1 if enable_thinking else 0
        cached = dict(
            conn.execute(
                "SELECT input_sha256, tokens FROM token_counts WHERE enable_thinking=?",
                (think_flag,),
            ).fetchall()
        )
        uncached: dict[str, tuple[str, str, str]] = {}
        for rec in records:
            if rec.input_sha256 not in cached and rec.input_sha256 not in uncached:
                uncached[rec.input_sha256] = (rec.input_sha256, rec.system_prompt, rec.user_prompt)

        if uncached:
            items = list(uncached.values())
            if len(items) < 20 or workers <= 1:
                _init_tok_worker(str(tokenizer_path), enable_thinking)
                results = [_count_one_tok_worker(it) for it in items]
            else:
                with ProcessPoolExecutor(
                    max_workers=min(workers, len(items)),
                    initializer=_init_tok_worker,
                    initargs=(str(tokenizer_path), enable_thinking),
                ) as pool:
                    results = list(pool.map(_count_one_tok_worker, items, chunksize=8))
            with conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO token_counts (input_sha256, enable_thinking, tokens) VALUES (?, ?, ?)",
                    [(h, think_flag, cnt) for h, cnt in results],
                )
            for h, cnt in results:
                cached[h] = cnt

        return [cached[rec.input_sha256] for rec in records]
    finally:
        conn.close()
