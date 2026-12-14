import json
import numpy as np
import pyarrow.parquet as pq


def load_profiles(REF, wanted):
    profiles = {}
    for path in sorted(REF.glob("datasets/*/full_persona/chunks/*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=["pid", "persona_json"]):
            for row in batch.to_pylist():
                pid = int(row["pid"])
                if pid not in wanted:
                    continue
                assert pid not in profiles
                demo, full = {}, {}
                for block in json.loads(row["persona_json"]):
                    for question in block.get("Questions", []):
                        ans = question.get("Answers") or {}
                        val = ans.get("SelectedByPosition", ans.get("Values", ans.get("Text")))
                        if val is None:
                            continue
                        for i, v in enumerate(val if isinstance(val, list) else [val]):
                            key = str((block.get("BlockName"), question["QuestionID"], question.get("QuestionText"), i))
                            try:
                                feature = float(v)
                                if not np.isfinite(feature):
                                    continue
                            except (TypeError, ValueError):
                                feature = str(v)
                            if question.get("QuestionType") == "MC":
                                feature = str(v)
                            full[key] = feature
                            if block.get("BlockName") == "Demographics":
                                demo[key] = feature
                profiles[pid] = demo, full

    assert set(profiles) == wanted
    return profiles
