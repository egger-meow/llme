"""Prepare three hiring prompts per person; read only source-job ratings from raw data."""
import argparse
import asyncio
import csv
import sqlite3
import time

import httpx
from pathlib import Path

import numpy as np
import pandas as pd

from twin500_sd.client import async_chat_completion, load_api_key, query_models
from twin500_sd.constants import DEFAULT_VLLM_ENDPOINT, REF_DIR, UPSTREAM_DIR, normalize_pid
from twin500_sd.prompts import build_study_prompts, compute_prompt_hash

SOURCE_COLUMNS = [f"Q{question}_{i}" for question in (22, 24, 27, 28) for i in range(1, 9)]
ALGO = "FL_7_DO_AlgorithmicHiring"
TEAM = "FL_7_DO_HiringTeam"


def evidence(values):
    lines = ["Additional survey history for this person (1 = strongly disagree, 7 = strongly agree)."]
    for job, ratings in enumerate(values.reshape(2, 8), 1):
        lines.append(f"Prior ratings for Job {job}, in the eight statements' displayed order: " +
                     ", ".join(map(str, ratings)))
    return "\n".join(lines)


def assignments():
    raw = pd.read_csv(UPSTREAM_DIR / ".dat/hiring_algorithms/raw_data/response.csv",
                      skiprows=[1, 2], usecols=["TWIN_ID", ALGO, TEAM, *SOURCE_COLUMNS])
    raw.index = raw.TWIN_ID.map(normalize_pid)
    assert raw.index.is_unique and (raw[ALGO].eq(1) ^ raw[TEAM].eq(1)).all()
    rng = np.random.default_rng(42)
    donors, values = {}, {}
    for algorithm, arm in raw.groupby(raw[ALGO].eq(1)):
        ids = rng.permutation(sorted(arm.index))
        donors.update(zip(ids, np.roll(ids, 1)))
        for pid in ids:
            columns = [f"Q{q}_{i}" for q in ((27, 28) if algorithm else (22, 24)) for i in range(1, 9)]
            ratings = raw.loc[pid, columns].to_numpy(float)
            assert np.isin(ratings, np.arange(1, 8)).all()
            values[pid] = ratings.astype(int)
    assert set(donors.values()) == set(raw.index)
    cfg, records = build_study_prompts("hiring_algorithms")
    assert len(records) == len(raw) and {r.pid for r in records} == set(raw.index)
    for record in records:
        donor = donors[record.pid]
        assert donor != record.pid and (raw.at[donor, ALGO] == 1) == (raw.at[record.pid, ALGO] == 1)
        for name, source in [("profile", None), ("own", record.pid), ("other", donor)]:
            prompt = make_prompt(record.user_prompt, cfg.persona_question_prompt_separator,
                                 evidence(values[source]) if source else None)
            digest = compute_prompt_hash(record.system_prompt, prompt)
            if source is None:
                assert digest == record.input_sha256
            yield record, name, source, digest, prompt

async def main(infer, concurrency=1):
    folder = REF_DIR / "runs/hiring-evidence"
    folder.mkdir(exist_ok=True)
    model = "qwen3.5-9b-twin500-ft64-answer-only"
    if infer:
        key = load_api_key()
        served = query_models(DEFAULT_VLLM_ENDPOINT, key)
        if model not in {entry["id"] for entry in served["data"]}:
            raise ValueError("Expected answer-only adapter on local endpoint")
    tmp = folder / "conditions.tmp"
    with sqlite3.connect(folder / "results.sqlite") as db, tmp.open("w") as f:
        db.execute("CREATE TABLE IF NOT EXISTS replies (pid TEXT, arm TEXT, digest TEXT, content TEXT, finish TEXT, PRIMARY KEY(pid, arm))")
        writer = csv.writer(f)
        writer.writerow(["pid", "condition", "source_pid", "input_sha256"])
        count = 0
        async with httpx.AsyncClient(timeout=1800) as client:
            async def request(record, arm, digest, prompt):
                reply = await async_chat_completion(client, DEFAULT_VLLM_ENDPOINT, key, model,
                                                   record.system_prompt, prompt, temperature=0.,
                                                   max_tokens=16384, enable_thinking=False, seed=42)
                db.execute("INSERT INTO replies VALUES (?,?,?,?,?)",
                           (record.pid, arm, digest, reply["content"], reply["finish_reason"]))
                db.commit()
                print(f"{time.time():.2f} {arm} {reply['finish_reason']}")

            pending = []
            for record, arm, source, digest, prompt in assignments():
                writer.writerow([record.pid, arm, source, digest])
                count += 1
                if not infer:
                    continue
                saved = db.execute("SELECT digest FROM replies WHERE pid=? AND arm=?", (record.pid, arm)).fetchone()
                if saved:
                    if saved[0] != digest:
                        raise ValueError("Prompt changed since previous run")
                    continue
                pending.append(asyncio.create_task(request(record, arm, digest, prompt)))
                if len(pending) == concurrency:
                    await asyncio.gather(*pending)
                    pending.clear()
            await asyncio.gather(*pending)
    tmp.replace(folder / "conditions.csv")
    print(f"{count} verified prompt assignments")


def make_prompt(original, separator, history):
    if history is None:
        return original
    boundary = "\n\n" + separator.rstrip() + "\n\n"
    assert original.count(boundary) == 1
    return original.replace(boundary, "\n\n" + history + boundary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--infer", action="store_true")
    parser.add_argument("--concurrency", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    asyncio.run(main(args.infer, args.concurrency))
