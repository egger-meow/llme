"""Fivefold held-person ridge and same-person carry-forward on 16 hiring ratings."""
from profiles import load_profiles
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REF = ROOT / "ref/twin500_sd"
raw = pd.read_csv(next(REF.glob("upstream/*/.dat/hiring_algorithms/raw_data/response.csv")), skiprows=[1, 2])
assert raw.TWIN_ID.is_unique
group = raw.FL_7_DO_AlgorithmicHiring.eq(1).to_numpy()
assert np.all(group != raw.FL_7_DO_HiringTeam.eq(1))
scores = np.column_stack([
    np.where(group, raw[f"Q{algo}_{i}"], raw[f"Q{team}_{i}"])
    for algo, team in zip([27, 28, 29, 30], [22, 24, 25, 26]) for i in range(1, 9)
]).astype(float)
assert np.isfinite(scores).all()
targets = scores[:, 16:]
profiles = load_profiles(REF, set(raw.TWIN_ID.astype(int)))
predictions = {"carry_forward": scores[:, :16]}
for index, name in enumerate(["demographics", "full_history"]):
    rows = [profiles[int(pid)][index] for pid in raw.TWIN_ID]
    pred = np.empty_like(targets)
    rng = np.random.default_rng(42)
    for g in (True, False):
        ids = np.flatnonzero(group == g)
        folds = np.array_split(rng.permutation(ids), 5)
        for te in folds:
            tr = np.setdiff1d(ids, te)
            def items(row):
                for key, value in row.items():
                    if isinstance(value, str):
                        yield (key, value), 1.
                    else:
                        yield (key,), value
            columns = {key: j for j, key in enumerate(sorted({k for i in tr for k, _ in items(rows[i])}))}
            def matrix(indices):
                arr = np.zeros((len(indices), len(columns)))
                for j, person in enumerate(indices):
                    for key, value in items(rows[person]):
                        if key in columns:
                            arr[j, columns[key]] = value
                return arr
            x, z = matrix(tr), matrix(te)
            mu, sd = x.mean(0), x.std(0)
            sd[sd == 0] = 1.
            x, z = (x-mu)/sd, (z-mu)/sd
            gram = x @ x.T + len(tr)*np.eye(len(tr))
            center = targets[tr].mean(0)
            pred[te] = center + (z @ x.T) @ np.linalg.solve(gram, targets[tr]-center)
    predictions[name] = pred

def correlations(x, y, groups):
    x, y = x.copy(), y.copy()
    for g in (True, False):
        x[groups == g] -= x[groups == g].mean(axis=0)
        y[groups == g] -= y[groups == g].mean(axis=0)
    return (x*y).sum(axis=0) / np.sqrt((x*x).sum(axis=0)*(y*y).sum(axis=0))

def pooled(rs):
    return np.tanh(np.arctanh(rs).mean(axis=0))

rng = np.random.default_rng(42)
bootstrap = []
for _ in range(2000):
    ids = np.concatenate([rng.choice(a, len(a)) for a in (np.flatnonzero(group), np.flatnonzero(~group))])
    bootstrap.append([pooled(correlations(x[ids], targets[ids], group[ids])) for x in predictions.values()])
out = pd.DataFrame({k: correlations(x, targets, group) for k, x in predictions.items()},
                   index=[f"job{j}_item{i}" for j in (3,4) for i in range(1,9)])
out.to_csv(Path(__file__).with_name("history_by_item.csv"))
print("Participants", len(raw))
print(pooled(out))
print("Paired full minus demographics", pooled(out.full_history)-pooled(out.demographics),
      np.quantile(np.subtract(*np.array(bootstrap).T[[2,1]]), [.025,.975]))
