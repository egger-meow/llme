"""Unit tests for the twin500_sd replication package."""

from __future__ import annotations

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from twin500_sd.constants import normalize_pid
from twin500_sd.evaluate import _filter_strict_twin_csv
from twin500_sd.finetune_data import (
    lossless_compact_persona,
    mask_answers,
    split_persona_into_question_chunks,
)
from twin500_sd.finetune_eval import (
    decompose_variance,
    outcome_arm_for_pid,
    run_paired_bootstrap,
)
from twin500_sd.metrics import compute_sd_metrics
from twin500_sd.parse_and_impute import (
    clear_all_answers,
    extract_importid_map,
    extract_numeric_importid_map,
    impute_survey_json,
    iter_non_descriptive_questions,
    parse_llm_json,
)
from twin500_sd.report_fig17 import (
    compute_vector_metrics_full,
    fisher_z_average,
    summarize_distribution,
)
from twin500_sd.runner import export_jsonl, init_db


class TestNormalizePid(unittest.TestCase):
    def test_variants(self) -> None:
        self.assertEqual(normalize_pid("pid_2"), "2")
        self.assertEqual(normalize_pid("PID_0010"), "10")
        self.assertEqual(normalize_pid("2"), "2")
        self.assertEqual(normalize_pid(2), "2")
        self.assertEqual(normalize_pid(2.0), "2")

    def test_invalid(self) -> None:
        for bad in (None, True, "", "  ", float("nan")):
            with self.assertRaises(ValueError):
                normalize_pid(bad)


class TestParseLlmJson(unittest.TestCase):
    def test_strict(self) -> None:
        obj, mode = parse_llm_json('{"Q1": {"Answers": {"SelectedByPosition": 1}}}')
        self.assertEqual(mode, "strict")
        self.assertEqual(obj["Q1"]["Answers"]["SelectedByPosition"], 1)

    def test_repaired_comments_fences_and_trailing_comma(self) -> None:
        raw = """Here is the response:
```json
{
  "Q1": {
    "Answers": {
      "SelectedByPosition": 1, // option pos
      "SelectedText": "Yes"
    }
  },
  "Q2": {
    "Answers": {
      "Text": "See https://example.com // keep inside string",
    }
  },
}
```"""
        obj, mode = parse_llm_json(raw)
        self.assertEqual(mode, "repaired")
        self.assertEqual(obj["Q1"]["Answers"]["SelectedByPosition"], 1)
        self.assertEqual(
            obj["Q2"]["Answers"]["Text"],
            "See https://example.com // keep inside string",
        )

    def test_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_llm_json("   ")


class TestAntiLeakageAndImputation(unittest.TestCase):
    def setUp(self) -> None:
        self.sample_survey = json.dumps(
            {
                "EmbeddedData": {"Segment": "1", "target": "female"},
                "Elements": [
                    {
                        "ElementType": "Block",
                        "Questions": [
                            {"QuestionID": "QID_DESC", "is_descriptive": True},
                            {
                                "QuestionID": "QID1367",
                                "QuestionType": "MC",
                                "Options": ["Agree"],
                                "Settings": {"Selector": "SAVR"},
                                "Answers": {"SelectedByPosition": 1, "SelectedText": "Agree"},
                            },
                            {
                                "QuestionID": "QID1396",
                                "QuestionType": "MC",
                                "Options": ["1: Not at all fair", "2", "3", "4", "5", "6", "7", "8", "9: Very fair"],
                                "Settings": {"Selector": "SAHR"},
                                "Answers": {"SelectedByPosition": 8, "SelectedText": "8"},
                            },
                            {
                                "QuestionID": "QID1451",
                                "QuestionType": "TE",
                                "Settings": {"Selector": "ML"},
                                "Answers": {"Text": "Human secret comment"},
                            },
                        ],
                    }
                ],
            }
        )

    def test_no_human_answer_leakage_when_none_or_partial(self) -> None:
        cleared = clear_all_answers(json.loads(self.sample_survey))
        for q in cleared["Elements"][0]["Questions"]:
            self.assertNotIn("Answers", q)

        partial = impute_survey_json(
            self.sample_survey,
            {"Q1": {"Answers": {"SelectedByPosition": 1, "SelectedText": "Agree"}}},
        )
        extracted = extract_numeric_importid_map(partial)
        self.assertEqual(extracted.get("QID1367"), 1)
        self.assertNotIn("QID1396", extracted)
        self.assertNotIn("QID1451_TEXT", extracted)

    def test_full_imputation(self) -> None:
        imputed = impute_survey_json(
            self.sample_survey,
            {
                "Q1": {"Answers": {"SelectedByPosition": 1}},
                "Q2": {"Answers": {"SelectedByPosition": 5}},
                "Q3": {"Answers": {"Text": "Twin comment"}},
            },
        )
        extracted = extract_numeric_importid_map(imputed)
        self.assertEqual(extracted["QID1367"], 1)
        self.assertEqual(extracted["QID1396"], 5)
        self.assertEqual(extracted["QID1451_TEXT"], "Twin comment")
        self.assertEqual(extracted["Segment"], "1")


class TestSdMetrics(unittest.TestCase):
    def test_ddof0_and_edge_cases(self) -> None:
        h = [1.0, 3.0, 5.0, float("nan")]
        t = [2.0, 2.0, 2.0, 9.0]
        res = compute_sd_metrics(h, t)
        self.assertEqual(res["paired_n"], 3)
        self.assertAlmostEqual(float(res["human_sd"]), float(np.std([1.0, 3.0, 5.0], ddof=0)))
        self.assertEqual(res["twin_sd"], 0.0)
        self.assertEqual(res["sd_ratio"], 0.0)

        res_const_h = compute_sd_metrics([4.0, 4.0, 4.0], [1.0, 2.0, 3.0])
        self.assertTrue(math.isnan(float(res_const_h["sd_ratio"])))

        res_small = compute_sd_metrics([1.0], [2.0])
        self.assertTrue(math.isnan(float(res_small["sd_ratio"])))


class TestSqliteExport(unittest.TestCase):
    def test_init_and_jsonl_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "records.sqlite"
            jsonl_path = Path(tmp) / "responses.jsonl"
            conn = init_db(db_path)
            conn.execute(
                """
                INSERT INTO responses (
                    pid, raw_pid, study, condition_json, question_keys_json,
                    input_sha256, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("10", "pid_10", "targeting_fairness", "{}", '["Q1","Q2"]', "abc", "strict", "2026-01-01T00:00:00Z"),
            )
            conn.commit()
            export_jsonl(conn, jsonl_path)
            conn.close()
            lines = jsonl_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["pid"], "10")


class TestRecursiveAndMultiStudyExtraction(unittest.TestCase):
    def test_recursive_branch_and_mavr_and_options_columns_ids(self) -> None:
        nested_survey = json.dumps(
            {
                "Elements": [
                    {
                        "ElementType": "Branch",
                        "Elements": [
                            {
                                "ElementType": "Group",
                                "Elements": [
                                    {
                                        "ElementType": "Block",
                                        "Questions": [
                                            {
                                                "QuestionID": "QID10",
                                                "QuestionType": "MC",
                                                "Options": ["Alpha", "Beta", "Gamma"],
                                                "OptionsID": ["101", "102", "103"],
                                                "Settings": {"Selector": "MAVR"},
                                            },
                                            {
                                                "QuestionID": "QID20",
                                                "QuestionType": "Matrix",
                                                "Statements": ["Row1", "Row2"],
                                                "StatementsID": ["1", "3"],
                                                "Columns": ["Low", "High"],
                                                "ColumnsID": ["5", "9"],
                                            },
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                ]
            }
        )
        qs = iter_non_descriptive_questions(json.loads(nested_survey))
        self.assertEqual([q["QuestionID"] for q in qs], ["QID10", "QID20"])

        imputed = impute_survey_json(
            nested_survey,
            {
                "Q1": {"Answers": {"SelectedByPosition": [1, 3], "SelectedText": ["Alpha", "Gamma"]}},
                "Q2": {"Answers": {"SelectedByPosition": [2, 1], "SelectedText": ["High", "Low"]}},
            },
        )
        vals_map = extract_importid_map(imputed, mode="values")
        self.assertEqual(vals_map["QID10_101"], 1)
        self.assertEqual(vals_map["QID10_103"], 1)
        self.assertNotIn("QID10_102", vals_map)
        self.assertEqual(vals_map["QID20_1"], 9)
        self.assertEqual(vals_map["QID20_3"], 5)

        labels_map = extract_importid_map(imputed, mode="labels")
        self.assertEqual(labels_map["QID10_101"], "Alpha")
        self.assertEqual(labels_map["QID10_103"], "Gamma")
        self.assertEqual(labels_map["QID20_1"], "High")
        self.assertEqual(labels_map["QID20_3"], "Low")


class TestSnapshotScoring(unittest.TestCase):
    def test_single_row_matrix_uses_canonical_label(self):
        survey = {"Elements": [{"ElementType": "Block", "Questions": [{
            "QuestionID": "QID10", "QuestionType": "Matrix",
            "Rows": ["Rate this"], "Columns": ["Disagree", "Agree"],
        }]}]}
        response = {"Q1": {"Answers": {"SelectedByPosition": 2, "SelectedText": "agree a little"}}}
        imputed = impute_survey_json(json.dumps(survey), response)
        self.assertEqual(extract_importid_map(imputed, mode="labels"), {"QID10_1": "Agree"})

    def test_junk_fees_ignores_display_order(self):
        categories = ["Hotel", "Car", "Ticket", "Food", "Apart", "Health", "CC"]
        header = ["TWIN_ID"] + [col for cat in categories for col in
                                (cat + ".MCQ", cat + ".MCQ_DO_1", cat + ".Fair")]
        valid = ["1"] + ["1", "2", "4"] * 6 + ["", "", ""]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "responses.csv"
            with path.open("w", newline="") as f:
                csv.writer(f).writerows([header, header, header, valid])
            self.assertEqual(_filter_strict_twin_csv("junk_fees", path), [])


class TestVectorAndFig17Metrics(unittest.TestCase):
    def test_accuracy_excluded_and_glass_delta_and_fisher_z(self) -> None:
        res = compute_vector_metrics_full(
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 3.0, 4.0, 5.0],
            outcome="fair1",
            dv_min=1.0,
            dv_max=9.0,
        )
        self.assertAlmostEqual(float(res["sd_ratio"]), 1.0)
        self.assertAlmostEqual(float(res["mae"]), 1.0)
        self.assertAlmostEqual(float(res["accuracy"]), 1.0 - 1.0 / 8.0)
        self.assertAlmostEqual(float(res["pearson_r"]), 1.0)
        self.assertAlmostEqual(float(res["glass_delta_abs"]), 1.0 / float(np.std([1, 2, 3, 4], ddof=0)))

        res_excl = compute_vector_metrics_full(
            [1.0, 2.0, 3.0],
            [1.5, 2.5, 3.5],
            outcome="log_WTP",
            dv_min=0.0,
            dv_max=10.0,
        )
        self.assertTrue(math.isnan(float(res_excl["accuracy"])))

        fz = fisher_z_average([0.2, 0.4], weights=[100, 300])
        expected_fz = math.tanh((100 * math.atanh(0.2) + 300 * math.atanh(0.4)) / 400.0)
        self.assertAlmostEqual(fz, expected_fz)

        import pandas as pd

        dist = summarize_distribution(pd.DataFrame({"sd_ratio": [0.0, 0.4, 0.9, 1.3, 1.8]}), "m")
        self.assertEqual(dist["n_outcomes"], 5)
        self.assertEqual(dist["n_lt_1"], 3)
        self.assertEqual(dist["n_gt_1"], 2)
        self.assertEqual(dist["n_eq_0"], 1)


class TestFinetuneDataAndEval(unittest.TestCase):
    def test_lossless_compact_and_mask_preserves_all_questions(self) -> None:
        raw = (
            "Q1 text?\nQuestion Type: Single Choice\nOptions:\n  1 - Yes\n  2 - No\nAnswer: 1 - Yes\n\n"
            "Q2 text?\nQuestion Type: Single Choice\nOptions:\n  1 - Low\n  2 - High\nAnswer: 2 - High\n\n"
            "Q3 text?\nQuestion Type: Text\nAnswer: Something   extra\n"
        )
        compact = lossless_compact_persona(raw)
        masked = mask_answers(compact)
        self.assertEqual(compact.count("\nAnswer:"), 3)
        self.assertEqual(masked.count("\nAnswer: [Masked]"), 3)
        self.assertIn("Q2 text?", masked)
        self.assertIn("Q3 text?", masked)
        chunks = split_persona_into_question_chunks(compact, n_chunks=3)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(sum(c.count("Answer:") for c in chunks), 3)

    def test_law_of_total_variance_and_bootstrap_determinism(self) -> None:
        vals = np.array([1.0, 3.0, 7.0, 9.0])
        grp = np.array([0, 0, 1, 1])
        dec = decompose_variance(vals, grp)
        self.assertAlmostEqual(dec["v_total"], dec["v_within"] + dec["v_between"])
        self.assertAlmostEqual(dec["within_sd"], 1.0)
        self.assertAlmostEqual(dec["between_sd"], 3.0)
        self.assertEqual(outcome_arm_for_pid("hiring_algorithms", "job2_item3", "p1", {"p1": "AlgorithmicHiring"}), "team")
        self.assertEqual(outcome_arm_for_pid("hiring_algorithms", "Q6", "p1", {"p1": "AlgorithmicHiring"}), "ALL")

        ov = [
            {
                "study": "targeting_fairness",
                "outcome": "fair1",
                "dv_min": 1.0,
                "dv_max": 9.0,
                "dv_range": 8.0,
                "pids": ["1", "2", "3", "4"],
                "sample_arms": {"1": "S1", "2": "S1", "3": "S2", "4": "S2"},
                "arm_codes": np.array([0, 0, 1, 1]),
                "human": np.array([2.0, 4.0, 6.0, 8.0]),
                "models": {
                    "Qwen3.5-9B (Orig, T=0)": np.array([3.0, 3.5, 6.5, 7.0]),
                    "Qwen3.5-9B (FT-64, T=0)": np.array([2.2, 3.8, 6.2, 7.8]),
                },
            }
        ]
        df1, _ = run_paired_bootstrap(ov, ["Qwen3.5-9B (Orig, T=0)", "Qwen3.5-9B (FT-64, T=0)"], n_boot=50, seed=42)
        df2, _ = run_paired_bootstrap(ov, ["Qwen3.5-9B (Orig, T=0)", "Qwen3.5-9B (FT-64, T=0)"], n_boot=50, seed=42)
        self.assertTrue(df1.equals(df2))
        self.assertIn("Qwen_FT_minus_Orig", set(df1["subject"]))


if __name__ == "__main__":
    unittest.main()
