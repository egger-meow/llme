"""Resumable PID-grouped async inference runner backed by SQLite + JSONL exports."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .client import async_chat_completion, discover_vllm_endpoint, load_api_key
from .constants import DEFAULT_VLLM_ENDPOINT, RUNS_DIR
from .parse_and_impute import parse_llm_json
from .prompts import PromptRecord, StudyConfig, build_study_prompts, count_chat_tokens, load_full_personas

SUCCESS_STATUSES = ("strict", "repaired")


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS responses (
            pid TEXT PRIMARY KEY,
            raw_pid TEXT NOT NULL,
            study TEXT NOT NULL,
            condition_json TEXT NOT NULL,
            question_keys_json TEXT NOT NULL,
            input_sha256 TEXT NOT NULL,
            prompt_tokens_est INTEGER,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            reasoning_tokens INTEGER,
            total_tokens INTEGER,
            finish_reason TEXT,
            raw_response TEXT,
            raw_reasoning TEXT,
            parsed_json TEXT,
            status TEXT NOT NULL,
            error_detail TEXT,
            elapsed_sec REAL,
            response_model TEXT,
            system_fingerprint TEXT,
            request_id TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def export_jsonl(conn: sqlite3.Connection, jsonl_path: Path) -> None:
    cur = conn.execute(
        """
        SELECT pid, raw_pid, study, condition_json, question_keys_json, input_sha256,
               prompt_tokens_est, prompt_tokens, completion_tokens, reasoning_tokens,
               total_tokens, finish_reason, raw_response, raw_reasoning, parsed_json,
               status, error_detail, elapsed_sec, response_model, system_fingerprint,
               request_id, created_at
        FROM responses
        ORDER BY CAST(pid AS INTEGER), pid
        """
    )
    cols = [d[0] for d in cur.description]
    tmp = jsonl_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in cur:
            f.write(json.dumps(dict(zip(cols, row)), ensure_ascii=False) + "\n")
    tmp.replace(jsonl_path)


async def _run_pid_grouped_async(
    run_name: str,
    study_bundles: list[tuple[str, StudyConfig, list[PromptRecord], list[int]]],
    endpoint: str,
    model_info: dict[str, Any],
    api_key: str,
    concurrency: int,
    enable_thinking: bool,
    temperature_override: float | None,
    max_tokens_override: int | None,
    limit: int | None,
    force: bool,
    retry_failed: bool,
    seed: int = 42,
    response_format: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    served_model = str(model_info["id"])
    server_max_len = int(model_info.get("max_model_len") or 65536)

    study_conns: dict[str, sqlite3.Connection] = {}
    study_locks: dict[str, asyncio.Lock] = {}
    study_meta_info: dict[str, dict[str, Any]] = {}
    tasks_by_pid: dict[str, list[tuple[str, StudyConfig, PromptRecord, int, float, int]]] = {}
    total_to_run = 0

    try:
        for study, cfg, records, token_ests in study_bundles:
            run_study_dir = RUNS_DIR / run_name / study
            run_study_dir.mkdir(parents=True, exist_ok=True)
            db_path = run_study_dir / "records.sqlite"
            jsonl_path = run_study_dir / "responses.jsonl"
            meta_path = run_study_dir / "run_meta.json"

            temperature = cfg.temperature if temperature_override is None else temperature_override
            requested_max_tokens = cfg.max_tokens if max_tokens_override is None else max_tokens_override
            max_prompt_est = max(token_ests) if token_ests else 0
            if max_prompt_est >= server_max_len - 128:
                raise RuntimeError(
                    f"[{study}] Prompt token estimate ({max_prompt_est}) exceeds server max_model_len ({server_max_len})"
                )

            conn = init_db(db_path)
            study_conns[study] = conn
            study_locks[study] = asyncio.Lock()

            existing = {
                pid: (status, in_hash)
                for pid, status, in_hash in conn.execute("SELECT pid, status, input_sha256 FROM responses")
            }

            target_pairs = list(zip(records, token_ests))
            if limit is not None:
                target_pairs = target_pairs[:limit]

            skipped = 0
            pending_here = 0
            for rec, tok_est in target_pairs:
                prev = existing.get(rec.pid)
                if prev and not force:
                    prev_status, prev_hash = prev
                    if prev_hash != rec.input_sha256:
                        raise RuntimeError(
                            f"Input prompt hash changed for PID {rec.pid} in '{run_name}/{study}'. Use a new --run name or --force."
                        )
                    if prev_status in SUCCESS_STATUSES or (not retry_failed and prev_status not in ("error",)):
                        skipped += 1
                        continue
                tasks_by_pid.setdefault(rec.pid, []).append(
                    (study, cfg, rec, tok_est, temperature, requested_max_tokens)
                )
                pending_here += 1
                total_to_run += 1

            run_meta = {
                "run_name": run_name,
                "study": study,
                "endpoint": endpoint,
                "served_model": served_model,
                "model_root": model_info.get("root"),
                "server_max_model_len": server_max_len,
                "temperature": temperature,
                "seed": seed,
                "requested_max_tokens": requested_max_tokens,
                "include_reasoning": cfg.include_reasoning,
                "enable_thinking": enable_thinking,
                "expected_n": len(records),
                "max_prompt_tokens_est": max_prompt_est,
                "min_prompt_tokens_est": min(token_ests) if token_ests else 0,
                "local_vllm_bridge": True,
                "yaml_config": str(cfg.yaml_path),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            if pending_here > 0 or not meta_path.is_file():
                meta_path.write_text(json.dumps(run_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            study_meta_info[study] = {
                "run_study_dir": run_study_dir,
                "jsonl_path": jsonl_path,
                "expected_n": len(records),
                "selected_n": len(target_pairs),
            }
            print(
                f"[{study}] selected={len(target_pairs)} | cached={skipped} | pending={pending_here}",
                flush=True,
            )

        if total_to_run > 0:
            pid_order = sorted(
                tasks_by_pid.keys(),
                key=lambda p: (int(p) if p.isdigit() else 10**9, p),
            )
            print(
                f"Starting PID-grouped inference: total_pending={total_to_run} across {len(pid_order)} PIDs | workers={concurrency}",
                flush=True,
            )

            queue: asyncio.Queue[str] = asyncio.Queue()
            for pid in pid_order:
                queue.put_nowait(pid)

            progress_lock = asyncio.Lock()
            done_count = 0
            start_t = time.perf_counter()

            timeout = httpx.Timeout(600.0, connect=30.0)
            limits = httpx.Limits(
                max_connections=max(concurrency * 2, 8),
                max_keepalive_connections=concurrency,
            )

            async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:

                async def worker(worker_id: int) -> None:
                    nonlocal done_count
                    while True:
                        try:
                            pid = queue.get_nowait()
                        except asyncio.QueueEmpty:
                            return
                        try:
                            # Process all pending studies for this PID sequentially so vLLM prefix cache stays warm
                            for study, _cfg, rec, tok_est, temperature, req_max_tokens in tasks_by_pid[pid]:
                                eff_max_tokens = min(req_max_tokens, max(256, server_max_len - tok_est - 64))
                                created_at = datetime.now(timezone.utc).isoformat()
                                try:
                                    resp = await async_chat_completion(
                                        client=client,
                                        endpoint=endpoint,
                                        api_key=api_key,
                                        model=served_model,
                                        system_prompt=rec.system_prompt,
                                        user_prompt=rec.user_prompt,
                                        temperature=temperature,
                                        seed=seed,
                                        max_tokens=eff_max_tokens,
                                        enable_thinking=enable_thinking,
                                        response_format=response_format,
                                    )
                                    content = resp["content"]
                                    finish = resp["finish_reason"]
                                    parsed_str: str | None = None
                                    err_detail: str | None = None

                                    if finish == "length":
                                        try:
                                            parsed_obj, _ = parse_llm_json(content)
                                            parsed_str = json.dumps(parsed_obj, ensure_ascii=False)
                                        except Exception as exc:
                                            err_detail = f"Truncated (finish_reason=length): {exc}"
                                        status = "truncated"
                                    else:
                                        try:
                                            parsed_obj, parse_mode = parse_llm_json(content)
                                            parsed_str = json.dumps(parsed_obj, ensure_ascii=False)
                                            status = parse_mode
                                        except Exception as exc:
                                            status = "parse_error"
                                            err_detail = str(exc)

                                    row_vals = (
                                        rec.pid,
                                        rec.raw_pid,
                                        rec.study,
                                        rec.condition_json,
                                        json.dumps(rec.question_keys),
                                        rec.input_sha256,
                                        tok_est,
                                        resp["prompt_tokens"],
                                        resp["completion_tokens"],
                                        resp["reasoning_tokens"],
                                        resp["total_tokens"],
                                        finish,
                                        content,
                                        resp["reasoning"],
                                        parsed_str,
                                        status,
                                        err_detail,
                                        resp["elapsed_sec"],
                                        resp["response_model"],
                                        resp["system_fingerprint"],
                                        resp["request_id"],
                                        created_at,
                                    )
                                except Exception as exc:
                                    row_vals = (
                                        rec.pid,
                                        rec.raw_pid,
                                        rec.study,
                                        rec.condition_json,
                                        json.dumps(rec.question_keys),
                                        rec.input_sha256,
                                        tok_est,
                                        None,
                                        None,
                                        None,
                                        None,
                                        None,
                                        None,
                                        None,
                                        None,
                                        "error",
                                        f"{type(exc).__name__}: {exc}",
                                        None,
                                        None,
                                        None,
                                        None,
                                        created_at,
                                    )

                                async with study_locks[study]:
                                    conn = study_conns[study]
                                    conn.execute(
                                        """
                                        INSERT OR REPLACE INTO responses (
                                            pid, raw_pid, study, condition_json, question_keys_json,
                                            input_sha256, prompt_tokens_est, prompt_tokens, completion_tokens,
                                            reasoning_tokens, total_tokens, finish_reason, raw_response,
                                            raw_reasoning, parsed_json, status, error_detail, elapsed_sec,
                                            response_model, system_fingerprint, request_id, created_at
                                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                        """,
                                        row_vals,
                                    )
                                    conn.commit()

                                async with progress_lock:
                                    done_count += 1
                                    st_val = row_vals[15]
                                    if done_count % 50 == 0 or done_count == total_to_run or st_val not in SUCCESS_STATUSES:
                                        elapsed_all = time.perf_counter() - start_t
                                        rate = done_count / max(elapsed_all, 1e-6)
                                        eta_min = (total_to_run - done_count) / max(rate, 1e-6) / 60.0
                                        req_t = f"{row_vals[17]:.2f}s" if row_vals[17] is not None else "err"
                                        print(
                                            f"  [{done_count}/{total_to_run}] {study} PID={rec.pid} status={st_val} "
                                            f"tok=({row_vals[7]},{row_vals[8]}) req={req_t} rate={rate:.2f}/s eta={eta_min:.1f}m",
                                            flush=True,
                                        )
                        finally:
                            queue.task_done()

                await asyncio.gather(*(worker(w) for w in range(max(1, concurrency))))

        summaries: list[dict[str, Any]] = []
        for study, _, _, _ in study_bundles:
            conn = study_conns[study]
            info = study_meta_info[study]
            export_jsonl(conn, info["jsonl_path"])
            counts = dict(conn.execute("SELECT status, COUNT(*) FROM responses GROUP BY status").fetchall())
            summaries.append(
                {
                    "study": study,
                    "run_dir": str(info["run_study_dir"]),
                    "expected_n": info["expected_n"],
                    "selected_n": info["selected_n"],
                    "status_counts": counts,
                }
            )
        return summaries
    finally:
        for conn in study_conns.values():
            conn.close()


def load_target_pids_by_study(pids_file: Path) -> dict[str, list[str]]:
    payload = json.loads(pids_file.read_text(encoding="utf-8"))
    if "eval_studies" in payload:
        return {
            study: list(info["pids"])
            for study, info in payload["eval_studies"].items()
        }
    return {str(k): list(v) for k, v in payload.items()}


def run_studies(
    run_name: str,
    studies: list[str],
    endpoint: str = DEFAULT_VLLM_ENDPOINT,
    model_id: str | None = None,
    concurrency: int = 3,
    enable_thinking: bool = False,
    temperature_override: float | None = None,
    max_tokens_override: int | None = None,
    limit: int | None = None,
    force: bool = False,
    retry_failed: bool = False,
    pids_by_study: dict[str, list[str]] | None = None,
    prompt_variant: str = "default",
    json_object: bool = False,
    seed: int = 42,
) -> list[dict[str, Any]]:
    api_key = load_api_key()
    resolved_endpoint, model_info = discover_vllm_endpoint(endpoint, api_key=api_key, model_id=model_id)
    print(
        f"Connected to vLLM: endpoint={resolved_endpoint} model={model_info['id']} max_model_len={model_info.get('max_model_len')}",
        flush=True,
    )
    personas = load_full_personas()
    bundles: list[tuple[str, StudyConfig, list[PromptRecord], list[int]]] = []
    for study in studies:
        cfg, records = build_study_prompts(study, personas=personas, prompt_variant=prompt_variant)
        if pids_by_study and study in pids_by_study:
            allowed = set(pids_by_study[study])
            records = [r for r in records if r.pid in allowed]
        token_ests = count_chat_tokens(records, enable_thinking=enable_thinking)
        bundles.append((study, cfg, records, token_ests))

    resp_fmt = {"type": "json_object"} if json_object else None
    return asyncio.run(
        _run_pid_grouped_async(
            run_name=run_name,
            study_bundles=bundles,
            endpoint=resolved_endpoint,
            model_info=model_info,
            api_key=api_key,
            concurrency=concurrency,
            enable_thinking=enable_thinking,
            temperature_override=temperature_override,
            max_tokens_override=max_tokens_override,
            limit=limit,
            force=force,
            retry_failed=retry_failed,
            response_format=resp_fmt,
            seed=seed,
        )
    )
