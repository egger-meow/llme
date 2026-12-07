"""Verify snapshot inputs and fairness scores; export only aggregate diagnostics."""
import argparse
import hashlib
import json
import sqlite3
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import MEGA_STUDY_HF_COMMIT, PERSONA_HF_COMMIT, RUNS_DIR, STUDIES, UPSTREAM_REPO_COMMIT
from .metrics import load_individual_level_csv
from .parse_and_impute import iter_blocks_recursive, iter_non_descriptive_questions, parse_llm_json
from .prompts import build_study_prompts, count_chat_tokens, load_full_personas
from .interim import pairs


def audit(run, out):
    personas = load_full_personas()
    checks, fairness = [], []
    root = RUNS_DIR / run
    for study in STUDIES:
        folder = root / study
        cfg, prompts = build_study_prompts(study, personas)
        tokens = count_chat_tokens(prompts, enable_thinking=False)
        golden = pairs(load_individual_level_csv(RUNS_DIR / "_golden_check" / study / "eval/meta analysis individual level.csv")).dropna()
        golden_max_diff = (golden.human - golden.twin).abs().max()
        meta = json.loads((folder / "run_meta.json").read_text())
        with sqlite3.connect((folder / "records.sqlite").as_uri() + "?mode=ro", uri=True) as db:
            hashes = dict(db.execute("select pid,input_sha256 from responses"))
            if study == "targeting_fairness":
                raw = dict(db.execute("select pid,raw_response from responses"))
                scored = pairs(load_individual_level_csv(folder / "eval/meta analysis individual level.csv")).loc["fair1"]
        key_errors = 0
        for prompt in prompts:
            survey = json.loads(prompt.survey_json_raw)
            questions = iter_non_descriptive_questions(survey)
            key_errors += len(questions) != len(prompt.question_keys)
            if study != "targeting_fairness":
                continue
            question = questions[1]
            assert question["QuestionName"] == "fair1" and len(question["Options"]) == 9
            vignette, = [q["QuestionText"] for b in iter_blocks_recursive(survey["Elements"])
                         for q in b["Questions"] if q.get("QuestionType") == "DB"]
            assert vignette in prompt.user_prompt and question["QuestionText"] in prompt.user_prompt
            if "broadly to the general public" in vignette:
                audience = "general public"
            elif "to women directly" in vignette:
                audience = "women directly"
            else:
                raise ValueError("Unexpected advertising scenario")
            parsed, _ = parse_llm_json(raw[prompt.pid])
            answer = parsed["Q2"]["Answers"]
            pos = int(answer["SelectedByPosition"])
            assert 1 <= pos <= 9
            twin = scored.loc[prompt.pid, "twin"]
            assert twin == pos
            fairness.append(dict(audience=audience, embedded_target=survey["EmbeddedData"]["target"],
                                 human=scored.loc[prompt.pid, "human"], twin=twin,
                                 exact_label_match=answer["SelectedText"] == question["Options"][pos-1]))
        hash_errors = sum(p.input_sha256 != hashes[p.pid] for p in prompts if p.pid in hashes)
        assert len(prompts) == meta["expected_n"] and not hashes.keys() - {p.pid for p in prompts}
        assert not hash_errors and not key_errors and np.isclose(golden_max_diff, 0)
        budgets = [min(cfg.max_tokens, max(256, meta["server_max_model_len"] - t - 64)) for t in tokens]
        assert all(t + b <= meta["server_max_model_len"] for t, b in zip(tokens, budgets))
        checks.append(dict(study=study, prompts=len(prompts), verified_hashes=len(hashes), hash_errors=hash_errors,
                           question_count_errors=key_errors, min_tokens=min(tokens), max_tokens=max(tokens),
                           requested_budget=cfg.max_tokens, minimum_budget=min(budgets),
                           reduced_budget_prompts=sum(b < cfg.max_tokens for b in budgets), golden_finite_pairs=len(golden),
                           golden_max_abs_difference=golden_max_diff))
    pd.DataFrame(checks).to_csv(out / "preflight.csv", index=False)
    f = pd.DataFrame(fairness)
    f.groupby(["audience","embedded_target"]).agg(n=("twin","size"), human_mean=("human","mean"),
            qwen_mean=("twin","mean"), raw_label_matches=("exact_label_match","sum")).to_csv(out / "fairness_conditions.csv")
    f.melt(id_vars="audience", value_vars=["human","twin"], var_name="respondent", value_name="score").groupby(
        ["audience","respondent","score"]).size().rename("count").to_csv(out / "fairness_scores.csv")
    metadata = dict(snapshot=run, source_run=meta["run_name"], sqlite_backup_completed_utc=json.loads((root/"snapshot_times.json").read_text()),
                    upstream_commit=UPSTREAM_REPO_COMMIT, persona_commit=PERSONA_HF_COMMIT, study_commit=MEGA_STUDY_HF_COMMIT,
                    inference={k:meta[k] for k in ["served_model","temperature","enable_thinking","include_reasoning","server_max_model_len","requested_max_tokens"]},
                    packages={k:version(k) for k in ["numpy","pandas","scipy","gensim","matplotlib","openai","pyarrow","transformers"]},
                    database_sha256={s:hashlib.sha256((root/s/"records.sqlite").read_bytes()).hexdigest() for s in STUDIES})
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.run, args.out)
