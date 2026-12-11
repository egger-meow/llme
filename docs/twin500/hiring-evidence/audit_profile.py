"""Check target extraction against the existing T=0 answer-only Qualtrics export."""
import json

import numpy as np
import pandas as pd

from twin500_sd.constants import RUNS_DIR, normalize_pid
from twin500_sd.parse_and_impute import parse_llm_json


def target_ratings(content):
    obj, _ = parse_llm_json(content)
    result = []
    for key in ("Q21", "Q22"):
        ratings = obj[key]["Answers"]["SelectedByPosition"]
        if len(ratings) != 8:
            raise ValueError(f"{key}: expected eight ratings")
        values = np.asarray(ratings, dtype=float)
        if values.shape != (8,) or not np.isin(values, range(1, 8)).all():
            raise ValueError(f"{key}: invalid score")
        result.extend(values)
    return np.asarray(result)


def main():
    root = RUNS_DIR / "qwen35-9b-ft64-answer-only-t0-nothink/hiring_algorithms"
    manifest = pd.read_csv(RUNS_DIR / "hiring-evidence/conditions.csv", dtype={"pid": str})
    profile = manifest[manifest.condition.eq("profile")].set_index("pid")
    exported = pd.read_csv(root / "qwen_twin_answers_sub100.csv", skiprows=[1, 2])
    exported.index = exported.TWIN_ID.map(normalize_pid)
    seen = set()
    for line in (root / "responses.jsonl").read_text().splitlines():
        record = json.loads(line)
        pid = normalize_pid(record["pid"])
        assert pid not in seen and record["input_sha256"] == profile.at[pid, "input_sha256"]
        seen.add(pid)
        row = exported.loc[pid]
        assert (row.FL_7_DO_AlgorithmicHiring == 1) != (row.FL_7_DO_HiringTeam == 1)
        bases = (29, 30) if row.FL_7_DO_AlgorithmicHiring == 1 else (25, 26)
        cols = [f"Q{base}_{i}" for base in bases for i in range(1, 9)]
        np.testing.assert_array_equal(target_ratings(record["raw_response"]), row[cols].to_numpy(float))
    assert seen == set(exported.index)
    print(f"{len(seen)} profile prompts matched; {len(seen)*16} target scores matched")


if __name__ == "__main__":
    main()
