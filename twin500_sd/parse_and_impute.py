"""Strict/repaired LLM JSON parsing, anti-leakage imputation, and 19-study Qualtrics CSV export."""

from __future__ import annotations

import copy
import csv
import gzip
import json
import re
from pathlib import Path
from typing import Any, Iterable

from .constants import (
    HUMAN_LABELS_FILENAMES,
    LABELS_STUDIES,
    UPSTREAM_DIR,
    normalize_pid,
)

_QID_IMPORT_RE = re.compile(r"^(?:\d+_)?QID\d+")


def _strip_json_comments_and_trailing_commas(text: str) -> str:
    """Strip // line comments and trailing commas outside JSON string literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_string = False
    escape = False

    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue

        out.append(ch)
        i += 1

    cleaned = "".join(out)
    result: list[str] = []
    i = 0
    n = len(cleaned)
    in_string = False
    escape = False
    while i < n:
        ch = cleaned[i]
        if in_string:
            result.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            result.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and cleaned[j] in " \t\r\n":
                j += 1
            if j < n and cleaned[j] in "}]":
                i += 1
                continue
        result.append(ch)
        i += 1
    return "".join(result)


def parse_llm_json(raw_text: str | None) -> tuple[dict[str, Any], str]:
    """Parse model output into a Q-keyed dict; return (data, 'strict'|'repaired')."""
    if raw_text is None or not raw_text.strip():
        raise ValueError("Empty model output")

    stripped = raw_text.strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj, "strict"
    except json.JSONDecodeError:
        pass

    candidate = stripped
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)```", candidate, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        candidate = fence_match.group(1).strip()

    if not candidate.startswith("{"):
        first = candidate.find("{")
        last = candidate.rfind("}")
        if first != -1 and last > first:
            candidate = candidate[first : last + 1]

    repaired = _strip_json_comments_and_trailing_commas(candidate)
    obj = json.loads(repaired)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object, got {type(obj).__name__}")
    return obj, "repaired"


def iter_blocks_recursive(elements: list[dict[str, Any]] | None) -> Iterable[dict[str, Any]]:
    """Depth-first traversal over Elements, entering Branch/Randomizer/Group containers."""
    for el in elements or []:
        if not isinstance(el, dict):
            continue
        if el.get("ElementType") == "Block":
            yield el
        nested = el.get("Elements")
        if isinstance(nested, list):
            yield from iter_blocks_recursive(nested)


def iter_non_descriptive_questions(survey_obj: dict[str, Any]) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    for block in iter_blocks_recursive(survey_obj.get("Elements")):
        for q in block.get("Questions", []):
            if q.get("is_descriptive") or q.get("is_meta"):
                continue
            questions.append(q)
    return questions


def clear_all_answers(survey_obj: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy with all human Answers stripped to prevent leakage."""
    cleaned = copy.deepcopy(survey_obj)
    for block in iter_blocks_recursive(cleaned.get("Elements")):
        for q in block.get("Questions", []):
            q.pop("Answers", None)
    return cleaned


def _coerce_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val) if val.is_integer() else None
    if isinstance(val, str):
        s = val.strip()
        if re.fullmatch(r"-?\d+", s):
            return int(s)
        if re.fullmatch(r"-?\d+\.0+", s):
            return int(float(s))
    return None


def _normalize_mc_answer(question: dict[str, Any], ans: dict[str, Any]) -> dict[str, Any]:
    selector = (question.get("Settings") or {}).get("Selector", "")
    options = question.get("Options") or []

    if selector in ("SAVR", "SAHR", "DL", ""):
        pos = ans.get("SelectedByPosition")
        if isinstance(pos, list) and len(pos) == 1:
            pos = pos[0]
        txt = ans.get("SelectedText")
        if isinstance(txt, list) and len(txt) == 1:
            txt = txt[0]
        norm_pos = _coerce_int(pos)
        if norm_pos is None and isinstance(txt, str) and options:
            for idx, opt in enumerate(options, 1):
                if str(opt).strip() == txt.strip():
                    norm_pos = idx
                    break
        if txt is None and norm_pos is not None and 1 <= norm_pos <= len(options):
            txt = options[norm_pos - 1]
        out: dict[str, Any] = {}
        if norm_pos is not None:
            out["SelectedByPosition"] = norm_pos
        if txt is not None:
            out["SelectedText"] = str(txt)
        return out

    # Multiple-select MC (MAVR / MAHR)
    pos_list = ans.get("SelectedByPosition")
    if isinstance(pos_list, (int, str)):
        pos_list = [pos_list]
    txt_list = ans.get("SelectedText")
    if isinstance(txt_list, str):
        txt_list = [txt_list]
    selected_ids = ans.get("Selected")

    norm_positions: list[int] = []
    if isinstance(pos_list, list):
        for p in pos_list:
            pi = _coerce_int(p)
            if pi is not None and (not options or 1 <= pi <= len(options)):
                norm_positions.append(pi)
    if not norm_positions and isinstance(txt_list, list) and options:
        for t in txt_list:
            for idx, opt in enumerate(options, 1):
                if str(opt).strip() == str(t).strip():
                    norm_positions.append(idx)
                    break

    out = {}
    if norm_positions:
        out["SelectedByPosition"] = norm_positions
        if options:
            out["SelectedText"] = [str(options[p - 1]) for p in norm_positions]
    elif isinstance(txt_list, list):
        out["SelectedText"] = [str(t) for t in txt_list]
    if isinstance(selected_ids, list):
        out["Selected"] = selected_ids
    return out


def _normalize_answer_for_question(question: dict[str, Any], raw_entry: Any) -> dict[str, Any]:
    if not isinstance(raw_entry, dict):
        return {}
    ans = raw_entry.get("Answers", raw_entry)
    if not isinstance(ans, dict):
        return {}

    qtype = question.get("QuestionType", "")
    if qtype == "MC":
        return _normalize_mc_answer(question, ans)
    if qtype == "TE":
        if "Text" in ans and ans["Text"] is not None:
            return {"Text": ans["Text"]}
        if "Values" in ans:
            return {"Values": ans["Values"]}
        return {}
    if qtype == "Matrix":
        out: dict[str, Any] = {}
        for key in ("SelectedByPosition", "SelectedText"):
            value = ans.get(key)
            if isinstance(value, list):
                out[key] = value
            elif len(question.get("Rows") or []) == 1 and isinstance(value, (int, str)):
                out[key] = [value]
        # The survey defines the label of every selected column position.
        cols = question.get("Columns") or []
        positions = out.get("SelectedByPosition", [])
        if positions and all((pos := _coerce_int(v)) is not None and 1 <= pos <= len(cols) for v in positions):
            out["SelectedText"] = [cols[int(_coerce_int(v)) - 1] for v in positions]
        return out
    if qtype in ("Slider", "CS"):
        if "Values" in ans and isinstance(ans["Values"], list):
            cleaned_vals = []
            for v in ans["Values"]:
                if isinstance(v, str):
                    s = v.strip().rstrip("%").strip()
                    cleaned_vals.append(s)
                else:
                    cleaned_vals.append(v)
            return {"Values": cleaned_vals}
        return dict(ans)
    return dict(ans)


def impute_survey_json(
    survey_json_raw: str,
    parsed_answers: dict[str, Any] | None,
) -> dict[str, Any]:
    """Start from a human-stripped copy of survey_json and impute parsed LLM answers."""
    base = json.loads(survey_json_raw)
    imputed = clear_all_answers(base)
    if not parsed_answers:
        return imputed

    questions = iter_non_descriptive_questions(imputed)
    for idx, q in enumerate(questions, 1):
        q_key = f"Q{idx}"
        if q_key in parsed_answers:
            norm = _normalize_answer_for_question(q, parsed_answers[q_key])
            if norm:
                q["Answers"] = norm
    return imputed


def _get_item_ids(question: dict[str, Any]) -> list[str]:
    if "Statements" in question or "StatementsID" in question:
        ids = question.get("StatementsID") or []
        texts = question.get("Statements") or []
    else:
        ids = question.get("RowsID") or []
        texts = question.get("Rows") or []
    if not ids and texts:
        ids = [str(i + 1) for i in range(len(texts))]
    return [str(x) for x in ids]


def _get_mc_option_ids(question: dict[str, Any]) -> list[str]:
    options = question.get("Options") or []
    opt_ids = question.get("OptionsID")
    if opt_ids and len(opt_ids) == len(options):
        return [str(x) for x in opt_ids]
    return [str(i + 1) for i in range(len(options))]


def _get_matrix_col_ids(question: dict[str, Any]) -> list[str]:
    cols = question.get("Columns") or []
    col_ids = question.get("ColumnsID")
    if col_ids and len(col_ids) == len(cols):
        return [str(x) for x in col_ids]
    return [str(i + 1) for i in range(len(cols))]


def _format_numeric_id(val_str: str) -> int | str:
    s = str(val_str).strip()
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.0+", s):
        return int(float(s))
    return s


def extract_importid_map(survey_obj: dict[str, Any], mode: str = "values") -> dict[str, Any]:
    """Extract {ImportId_key: value} from one survey_json object in 'values' or 'labels' mode."""
    if mode not in ("values", "labels"):
        raise ValueError(f"Unsupported mode: {mode}")

    out: dict[str, Any] = {}
    for k, v in (survey_obj.get("EmbeddedData") or {}).items():
        out[str(k)] = v

    for block in iter_blocks_recursive(survey_obj.get("Elements")):
        for q in block.get("Questions", []):
            qid = q.get("QuestionID", "")
            ans = q.get("Answers") or {}
            if not qid or not ans:
                continue
            qtype = q.get("QuestionType", "")
            selector = (q.get("Settings") or {}).get("Selector", "")

            if qtype == "MC":
                options = q.get("Options") or []
                opt_ids = _get_mc_option_ids(q)

                if selector in ("SAVR", "SAHR", "DL", ""):
                    pos = _coerce_int(ans.get("SelectedByPosition"))
                    txt = ans.get("SelectedText")
                    if pos is None and isinstance(txt, str) and options:
                        for idx, opt in enumerate(options, 1):
                            if str(opt).strip() == txt.strip():
                                pos = idx
                                break
                    if mode == "values":
                        if pos is not None and 1 <= pos <= len(opt_ids):
                            out[qid] = _format_numeric_id(opt_ids[pos - 1])
                        elif pos is not None:
                            out[qid] = pos
                        elif txt is not None:
                            out[qid] = txt
                    else:
                        if isinstance(txt, str) and txt != "":
                            out[qid] = txt
                        elif pos is not None and 1 <= pos <= len(options):
                            out[qid] = str(options[pos - 1])
                else:
                    # Multiple selection MC (MAVR / MAHR)
                    positions = ans.get("SelectedByPosition")
                    selected_texts = ans.get("SelectedText")
                    selected_ids = ans.get("Selected")
                    if isinstance(positions, list) and positions:
                        for p in positions:
                            pi = _coerce_int(p)
                            if pi is not None and 1 <= pi <= len(opt_ids):
                                oid = opt_ids[pi - 1]
                                if mode == "values":
                                    out[f"{qid}_{oid}"] = 1
                                else:
                                    out[f"{qid}_{oid}"] = str(options[pi - 1]) if pi <= len(options) else "1"
                    elif isinstance(selected_ids, list):
                        for oid in selected_ids:
                            oid_s = str(oid)
                            if mode == "values":
                                out[f"{qid}_{oid_s}"] = 1
                            else:
                                if oid_s in opt_ids:
                                    idx = opt_ids.index(oid_s)
                                    out[f"{qid}_{oid_s}"] = str(options[idx]) if idx < len(options) else "1"
                                else:
                                    out[f"{qid}_{oid_s}"] = oid_s
                    elif isinstance(selected_texts, list) and options:
                        for t in selected_texts:
                            for idx, opt in enumerate(options):
                                if str(opt).strip() == str(t).strip():
                                    oid = opt_ids[idx]
                                    out[f"{qid}_{oid}"] = 1 if mode == "values" else str(opt)
                                    break

            elif qtype == "Matrix":
                item_ids = _get_item_ids(q)
                cols = q.get("Columns") or []
                col_ids = _get_matrix_col_ids(q)
                sel = ans.get("SelectedByPosition") or []
                sel_txt = ans.get("SelectedText") or []
                for i, iid in enumerate(item_ids):
                    pos = _coerce_int(sel[i]) if i < len(sel) else None
                    tval = sel_txt[i] if i < len(sel_txt) else None
                    if pos is None and isinstance(tval, str) and cols:
                        for c_idx, c_opt in enumerate(cols, 1):
                            if str(c_opt).strip() == tval.strip():
                                pos = c_idx
                                break
                    if mode == "values":
                        if pos is not None and 1 <= pos <= len(col_ids):
                            out[f"{qid}_{iid}"] = _format_numeric_id(col_ids[pos - 1])
                        elif pos is not None:
                            out[f"{qid}_{iid}"] = pos
                        elif tval is not None:
                            out[f"{qid}_{iid}"] = tval
                    else:
                        if tval is not None and str(tval) != "":
                            out[f"{qid}_{iid}"] = str(tval)
                        elif pos is not None and 1 <= pos <= len(cols):
                            out[f"{qid}_{iid}"] = str(cols[pos - 1])

            elif qtype == "Slider":
                vals = ans.get("Values") or []
                has_multi = len(vals) > 1 or any(
                    k in q for k in ("Statements", "StatementsID", "Rows", "RowsID")
                )
                if has_multi:
                    item_ids = _get_item_ids(q)
                    if len(item_ids) >= len(vals) and item_ids:
                        for i, val in enumerate(vals):
                            if val is not None and str(val).strip() != "":
                                try:
                                    num = float(val)
                                    out[f"{qid}_{item_ids[i]}"] = int(num) if num.is_integer() else num
                                except (ValueError, TypeError):
                                    out[f"{qid}_{item_ids[i]}"] = str(val)
                    elif vals and vals[0] is not None and str(vals[0]).strip() != "":
                        try:
                            num = float(vals[0])
                            out[qid] = int(num) if num.is_integer() else num
                        except (ValueError, TypeError):
                            out[qid] = str(vals[0])
                elif vals and vals[0] is not None and str(vals[0]).strip() != "":
                    try:
                        num = float(vals[0])
                        out[qid] = int(num) if num.is_integer() else num
                    except (ValueError, TypeError):
                        out[qid] = str(vals[0])

            elif qtype == "TE":
                if any(k in q for k in ("Statements", "StatementsID", "Rows", "RowsID")):
                    item_ids = _get_item_ids(q)
                    texts = ans.get("Text")
                    if isinstance(texts, list):
                        for i, t in enumerate(texts):
                            if i < len(item_ids) and t is not None:
                                out[f"{qid}_{item_ids[i]}"] = str(t)
                    elif texts is not None:
                        out[f"{qid}_TEXT"] = str(texts)
                else:
                    txt = ans.get("Text")
                    if txt is not None and str(txt) != "":
                        out[f"{qid}_TEXT"] = str(txt)

            elif qtype == "CS":
                item_ids = _get_item_ids(q)
                vals = ans.get("Values") or []
                for i, val in enumerate(vals):
                    if i < len(item_ids) and val is not None and str(val).strip() != "":
                        try:
                            num = float(val)
                            out[f"{qid}_{item_ids[i]}"] = int(num) if num.is_integer() else num
                        except (ValueError, TypeError):
                            out[f"{qid}_{item_ids[i]}"] = str(val)

            else:
                if "Value" in ans and ans["Value"] is not None:
                    out[qid] = ans["Value"]
                elif ans.get("Values"):
                    out[qid] = ans["Values"][0]
                elif ans.get("Text") is not None:
                    out[qid] = ans["Text"]
    return out


def extract_numeric_importid_map(survey_obj: dict[str, Any]) -> dict[str, Any]:
    """Backward-compatible wrapper for numeric values extraction."""
    return extract_importid_map(survey_obj, mode="values")


def find_reference_csv_template(study: str) -> Path:
    """Locate the reference CSV template (labels CSV for LABELS_STUDIES, values CSV otherwise)."""
    study_results = UPSTREAM_DIR / "results" / study
    if not study_results.is_dir():
        raise FileNotFoundError(f"Results directory not found for {study}: {study_results}")

    if study in LABELS_STUDIES:
        fname = HUMAN_LABELS_FILENAMES[study]
        cand = study_results / fname
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"Human labels CSV not found: {cand}")

    for spec in sorted(study_results.iterdir()):
        cand = spec / "consolidated_original_answers_values.csv.gz"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"No consolidated_original_answers_values.csv.gz found under {study_results}")


def _load_template_rows(template_csv: Path) -> tuple[list[str], list[str], list[str], dict[str, list[str]]]:
    opener = gzip.open if template_csv.suffix == ".gz" else open
    with opener(template_csv, "rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        row0 = next(reader)
        row1 = next(reader)
        row2 = next(reader)
        twin_idx = row0.index("TWIN_ID") if "TWIN_ID" in row0 else None
        ref_by_pid: dict[str, list[str]] = {}
        if twin_idx is not None:
            for row in reader:
                if len(row) <= twin_idx:
                    continue
                raw_id = row[twin_idx].strip()
                if not raw_id:
                    continue
                try:
                    pid = normalize_pid(raw_id)
                except ValueError:
                    continue
                ref_by_pid[pid] = row
    return row0, row1, row2, ref_by_pid


def _classify_template_columns(
    headers: list[str], import_row: list[str]
) -> tuple[list[str | None], list[bool]]:
    """Return (import_key per col_idx, is_question_answer_col per col_idx)."""
    import_keys: list[str | None] = []
    is_q_col: list[bool] = []
    for col, cell in zip(headers, import_row):
        if col == "TWIN_ID":
            import_keys.append(None)
            is_q_col.append(False)
            continue
        imp_key: str | None = None
        q_answer = False
        if cell.startswith("{") and '"ImportId"' in cell:
            try:
                imp = json.loads(cell)
                imp_id = str(imp.get("ImportId", ""))
                choice_id = imp.get("choiceId")
                if imp_id and choice_id is not None:
                    imp_key = f"{imp_id}_{choice_id}"
                elif imp_id:
                    imp_key = imp_id
                if imp_id and _QID_IMPORT_RE.match(imp_id) and "_DO" not in imp_id:
                    q_answer = True
            except json.JSONDecodeError:
                pass
        import_keys.append(imp_key)
        is_q_col.append(q_answer)
    return import_keys, is_q_col


def export_survey_jsons_to_eval_csv(
    records: list[tuple[str, dict[str, Any]]],
    study: str,
    out_csv: Path,
    template_csv: Path | None = None,
) -> Path:
    """Write a Qualtrics-format CSV (3 header rows, TWIN_ID normalized) compatible with mega_study_evaluation.py."""
    tmpl = template_csv or find_reference_csv_template(study)
    headers, desc_row, import_row, ref_by_pid = _load_template_rows(tmpl)
    import_keys, is_q_col = _classify_template_columns(headers, import_row)
    mode = "labels" if study in LABELS_STUDIES else "values"

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerow(desc_row)
        writer.writerow(import_row)

        for raw_pid, survey_obj in records:
            pid = normalize_pid(raw_pid)
            extracted = extract_importid_map(survey_obj, mode=mode)
            ref_row = ref_by_pid.get(pid)
            row_vals: list[Any] = []
            for idx, col in enumerate(headers):
                if col == "TWIN_ID":
                    row_vals.append(pid)
                    continue
                if is_q_col[idx]:
                    imp_key = import_keys[idx]
                    if imp_key and imp_key in extracted:
                        val = extracted[imp_key]
                        row_vals.append("" if val is None else val)
                    else:
                        row_vals.append("")
                else:
                    # Non-question metadata column (e.g., Duration, *_DO, EmbeddedData)
                    imp_key = import_keys[idx]
                    if imp_key and imp_key in extracted:
                        val = extracted[imp_key]
                        row_vals.append("" if val is None else val)
                    elif col in extracted:
                        val = extracted[col]
                        row_vals.append("" if val is None else val)
                    elif ref_row is not None and idx < len(ref_row):
                        row_vals.append(ref_row[idx])
                    else:
                        row_vals.append("")
            writer.writerow(row_vals)
    return out_csv
