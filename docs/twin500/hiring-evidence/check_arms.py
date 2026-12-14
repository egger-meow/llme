"""Check two studies whose assignment fields are defined in finetune_data."""
import json
import numpy as np
import pandas as pd
from screen import OUT, official
from twin500_sd.prompts import MEGA_STUDY_DATA_DIR, normalize_pid

rows=[]
for study,field in [('privacy','Group'),('targeting_fairness','Segment')]:
    d=pd.read_parquet(MEGA_STUDY_DATA_DIR/f'{study}-00000-of-00001.parquet')
    arms=pd.Series({int(normalize_pid(row.PID)):json.loads(row.survey_json_with_human_response)['EmbeddedData'][field]
                    for row in d.itertuples()})
    for prefix in ('','demographics_only_'):
        data=official(study,prefix)
        assert data.shape[1]==2 and arms.loc[data.index].notna().all()
        x=data.twin.iloc[:,0]
        y=data.human.iloc[:,0]
        a=arms.loc[data.index]
        rx=x-x.groupby(a).transform('mean')
        ry=y-y.groupby(a).transform('mean')
        rows.append(dict(study=study,profile=prefix or 'full',n=len(x),arms=a.nunique(),raw=x.corr(y),
                         within=rx.corr(ry) if rx.std()>1e-10 else np.nan))
out=pd.DataFrame(rows)
print(out)
out.to_csv(OUT/'arm_check.csv',index=False)
