"""Check response repetition against raw completions independently of the JSON parser."""
import json
import re
import sqlite3
import numpy as np
import pandas as pd
from score_conditions import ARMS, RUNS_DIR, load_results, summarize
from screen import OUT, official
from twin500_sd.prompts import MEGA_STUDY_DATA_DIR


def extract(content, keys):
    out = []
    for k in keys:
        segment, = re.findall(r'"Q'+str(k)+r'"\s*:\s*\{[^{}]*"Answers"\s*:\s*\{([^{}]*)\}',content)
        raw, = re.findall(r'"SelectedByPosition"\s*:\s*(\[[^\]]*\])',segment)
        values = json.loads(raw)
        if len(values)!=8 or not np.isin(values,range(1,8)).all():
            raise ValueError
        out.extend(values)
    return np.array(out,float)


def main():
    ids,y,p,g,m = load_results()
    survey = pd.read_parquet(MEGA_STUDY_DATA_DIR/'hiring_algorithms-00000-of-00001.parquet')
    for j in range(1,5):
        assert survey.survey_text.str.contains(fr'Q{18+j}:.*?Job {j}\b',regex=True,flags=re.S).all()
    db = sqlite3.connect(f'file:{RUNS_DIR}/hiring-evidence/results.sqlite?mode=ro',uri=True)
    data = {(pid,arm):extract(c,range(19,23)) for pid,arm,c in db.execute('select pid,arm,content from replies')}
    rows = []
    def report(name,x,idx,attempts):
        def score(v):
            if np.array_equal(v,y[idx]):
                return 1.
            r = summarize(y[idx],[v],g[idx])[0]
            return np.tanh(np.arctanh(r).mean())
        avg = x.mean(1,keepdims=True)
        rows.append(dict(model=name,attempts=attempts,n=len(x),same_jobs=(x[:,:8]==x[:,8:]).all(1).sum(),
                         flat16=(x.std(1)==0).sum(),r=score(x),scalar_r=score(np.repeat(avg,16,axis=1)),
                         mean_within_person_sd=x.std(1).mean()))
    ix = np.arange(len(y))
    report('human',y,ix,len(y))
    report('carry_forward',p[3],ix,len(y))
    cols = [f'job{j}_item{i}' for j in (3,4) for i in range(1,9)]
    report('GPT_full',official('hiring_algorithms').twin.loc[list(map(int,ids)),cols].to_numpy(float),ix,len(y))
    source = []
    for i,k in enumerate(ARMS[:3]):
        x = np.stack([data[pid,k] for pid in ids])
        np.testing.assert_array_equal(x[:,16:],p[i])
        report(k,p[i],ix,len(y))
        given = p[3] if k!='other' else p[3][pd.Index(ids).get_indexer(m.xs(k,level=1).loc[ids].source_pid.astype(int).astype(str))]
        source.append(dict(model=k,source_matches_all=(given==x[:,:16]).all(1).sum(),
                           source_cell_match=(given==x[:,:16]).mean(),flat32=(x.std(1)==0).sum(),
                           source_equals_target=(x[:,:16]==x[:,16:]).all(1).sum()))
    prior = {}
    for path in sorted(RUNS_DIR.glob('qwen*/hiring_algorithms/responses.jsonl')):
        raw = [json.loads(line) for line in path.read_text().splitlines()]
        out = {}
        for row in raw:
            try:
                out[row['pid']] = extract(row['raw_response'],[21,22])
            except (ValueError,TypeError,KeyError):
                continue
        if out:
            prior[path.parents[1].name] = out
            report(path.parents[1].name,np.stack(list(out.values())),np.array([ids.index(pid) for pid in out]),len(raw))
    pd.DataFrame(rows).to_csv(OUT/'patterns.csv',index=False)
    rows.clear()
    common = sorted(set.intersection(*(set(o) for o in prior.values())))
    idx = np.array([ids.index(pid) for pid in common])
    for k,out in prior.items():
        report(k,np.stack([out[pid] for pid in common]),idx,len(idx))
    report('human',y[idx],idx,len(idx))
    report('GPT_full',official('hiring_algorithms').twin.loc[list(map(int,common)),cols].to_numpy(float),idx,len(idx))
    pd.DataFrame(rows).to_csv(OUT/'matched.csv',index=False)
    pd.DataFrame(source).to_csv(OUT/'source.csv',index=False)


if __name__=='__main__':
    main()
