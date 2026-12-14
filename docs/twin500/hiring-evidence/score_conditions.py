"""Paired comparison across all three arms and the carry-forward benchmark."""
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from audit_profile import target_ratings
from twin500_sd.constants import RUNS_DIR, UPSTREAM_DIR, normalize_pid

ARMS = ["profile", "own", "other", "carry_forward"]


def summarize(truth, predictions, groups):
    arrays = np.stack([truth, *predictions])
    for g in np.unique(groups):
        mask = groups == g
        arrays[:, mask] -= arrays[:, mask].mean(axis=1, keepdims=True)
    norms = np.sqrt((arrays**2).sum(axis=1))
    scale = norms[:1]*norms[1:]
    corr = np.divide((arrays[:1]*arrays[1:]).sum(axis=1), scale,
                     out=np.full_like(scale, np.nan), where=scale>0)
    return corr


def load_results():
    folder = RUNS_DIR / "hiring-evidence"
    raw = pd.read_csv(UPSTREAM_DIR / ".dat/hiring_algorithms/raw_data/response.csv", skiprows=[1,2])
    raw.index = raw.TWIN_ID.map(normalize_pid)
    manifest = pd.read_csv(folder / "conditions.csv", dtype={"pid": str}).set_index(["pid", "condition"])
    assert raw.index.is_unique and manifest.index.is_unique
    assert set(manifest.index) == {(pid, arm) for pid in raw.index for arm in ARMS[:3]}
    with sqlite3.connect(f"file:{folder}/results.sqlite?mode=ro", uri=True) as db:
        replies = db.execute("SELECT pid,arm,digest,content,finish FROM replies").fetchall()
    if len(replies) != len(manifest):
        raise SystemExit(f"{len(replies)}/{len(manifest)} replies; paired analysis pending")
    valid, missing = {}, Counter()
    for pid, arm, digest, content, finish in replies:
        assert digest == manifest.at[(pid, arm), "input_sha256"]
        if finish != "stop":
            missing[arm, f"finish={finish}"] += 1
            continue
        try:
            valid[pid, arm] = target_ratings(content)
        except (ValueError, TypeError, KeyError) as exc:
            missing[arm, type(exc).__name__] += 1
    ids = [pid for pid in raw.index if all((pid, arm) in valid for arm in ARMS[:3])]
    print("Complete pairs", len(ids), "Excluded replies", dict(missing))
    group = raw.loc[ids, "FL_7_DO_AlgorithmicHiring"].eq(1).to_numpy()
    assert np.all(group != raw.loc[ids, "FL_7_DO_HiringTeam"].eq(1))
    ratings = np.column_stack([np.where(group, raw.loc[ids, f"Q{a}_{i}"], raw.loc[ids, f"Q{t}_{i}"])
                               for a,t in zip((27,28,29,30),(22,24,25,26)) for i in range(1,9)]).astype(float)
    assert np.isin(ratings, range(1,8)).all()
    pred = np.stack([np.stack([valid[pid,arm] for pid in ids]) for arm in ARMS[:3]] + [ratings[:,:16]])
    truth = ratings[:,16:]
    return ids, truth, pred, group, manifest


def main():
    ids, truth, pred, group, manifest = load_results()
    correlations = summarize(truth, pred, group)
    items = [f"job{j}_item{i}" for j in (3,4) for i in range(1,9)]
    pd.DataFrame(correlations.T, index=items, columns=ARMS).to_csv(Path(__file__).with_name("conditions_by_item.csv"))
    keep = np.isfinite(correlations).all(axis=0)
    print("Common estimable items", np.array(items)[keep])
    def pooled(corr):
        return np.tanh(np.arctanh(corr[:,keep]).mean(axis=1))
    point = pooled(correlations)
    print(dict(zip(ARMS, point)))
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(2000):
        sample = np.concatenate([rng.choice(a, len(a)) for a in (np.flatnonzero(group), np.flatnonzero(~group))])
        draws.append(pooled(summarize(truth[sample], pred[:,sample], group[sample])))
    draws = np.array(draws)
    for i,j in [(1,2),(1,0),(2,0),(1,3)]:
        diff = draws[:,i]-draws[:,j]
        print(ARMS[i], "minus", ARMS[j], point[i]-point[j], "95% paired interval",
              np.nanquantile(diff,[.025,.975]), "valid resamples", np.isfinite(diff).sum())


if __name__ == "__main__":
    main()
