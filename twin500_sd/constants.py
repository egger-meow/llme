"""Constants, pinned upstream versions, and ID normalization helpers."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "ref" / "twin500_sd"
UPSTREAM_DIR = REF_DIR / "upstream" / "Twin-2K-500-Mega-Study"
DATASETS_DIR = REF_DIR / "datasets"
PERSONA_CHUNKS_DIR = DATASETS_DIR / "Twin-2K-500" / "full_persona" / "chunks"
MEGA_STUDY_DATA_DIR = DATASETS_DIR / "Twin-2K-500-Mega-Study" / "data"
RUNS_DIR = REF_DIR / "runs"
BASELINES_CSV = Path(__file__).resolve().parent / "baselines" / "Twin500_SD_baselines.csv"

UPSTREAM_REPO_COMMIT = "afe2bb933fce377ed196f441a4c12962cb55a53a"
UPSTREAM_REPO_TARBALL_URL = (
    f"https://github.com/TianyiPeng/Twin-2K-500-Mega-Study/archive/{UPSTREAM_REPO_COMMIT}.tar.gz"
)

PERSONA_HF_REPO = "LLM-Digital-Twin/Twin-2K-500"
PERSONA_HF_COMMIT = "f883165a3026fde855dfd448e0cd16443ab257b6"
PERSONA_CHUNK_FILES = [f"full_persona/chunks/persona_chunk_{i:03d}.parquet" for i in range(1, 8)]

MEGA_STUDY_HF_REPO = "LLM-Digital-Twin/Twin-2K-500-Mega-Study"
MEGA_STUDY_HF_COMMIT = "0401b715a341ac4b5f98b4424b4aecf9d29570d0"

DEFAULT_VLLM_ENDPOINT = "http://127.0.0.1:8768/v1"
DEFAULT_API_KEY_FILE = Path("~/.config/lab-llm/api-key").expanduser()
DEFAULT_QWEN_TOKENIZER_PATH = Path("/home/cthou/NAS2/cthou/llm/models/base/Qwen3.5-9B")

STUDIES = [
    "accuracy_nudges",
    "affective_priming",
    "consumer_minimalism",
    "context_effects",
    "default_eric",
    "digital_certification",
    "hiring_algorithms",
    "idea_evaluation",
    "idea_generation",
    "infotainment",
    "junk_fees",
    "obedient_twins",
    "preference_redistribution",
    "privacy",
    "promiscuous_donors",
    "quantitative_intuition",
    "recommendation_algorithms",
    "story_beliefs",
    "targeting_fairness",
]

EXCLUDED_OUTCOMES = {"creativity_rating_byhuman"}

LABELS_STUDIES = {
    "context_effects",
    "default_eric",
    "idea_generation",
    "preference_redistribution",
    "quantitative_intuition",
}

HUMAN_LABELS_FILENAMES = {
    "context_effects": "context effects human data labels anonymized.csv.gz",
    "default_eric": "defaults human data labels anonymized.csv.gz",
    "idea_generation": "idea generation human data labels anonymized.csv.gz",
    "preference_redistribution": "preferences for redistribution human data labels anonymized.csv.gz",
    "quantitative_intuition": "quantitative intuition human data labels anonymized.csv.gz",
}

PUBLISHED_BASELINE_SPECS = [
    {
        "label": "GPT-4.1",
        "figure": "17",
        "temperature": 0.7,
        "spec_prefixes": [
            "full_persona_without_reasoning_",
            "full_persona_without_resoning_",
        ],
    },
    {
        "label": "GPT-4.1 (Fig. 18)",
        "figure": "18",
        "temperature": 0.0,
        "spec_prefixes": ["temperature_zero_"],
    },
    {
        "label": "DeepSeek-R1-0528",
        "figure": "17",
        "temperature": 0.0,
        "spec_prefixes": ["deepseek_"],
    },
    {
        "label": "Gemini 2.5 Flash",
        "figure": "17",
        "temperature": 0.0,
        "spec_prefixes": ["gemini_2"],
    },
    {
        "label": "Gemini 3 Pro",
        "figure": "17",
        "temperature": 1.0,
        "spec_prefixes": ["gemini_3_pro_"],
    },
    {
        "label": "GPT-5",
        "figure": "17",
        "temperature": 1.0,
        "spec_prefixes": ["GPT5_"],
    },
    {
        "label": "Fine-tuned GPT-4.1",
        "figure": "17",
        "temperature": 0.7,
        "spec_prefixes": [
            "full_persona_fine_tuned_temperature_7_jsonforced_",
            "full_persona_fine_tuned_temperature_7_",
        ],
    },
]


def normalize_pid(value: object) -> str:
    """Normalize PID / TWIN_ID values ('pid_2', '2', 2, 2.0) to canonical string ID."""
    if value is None:
        raise ValueError("Cannot normalize None PID")
    if isinstance(value, bool):
        raise ValueError(f"Invalid boolean PID: {value!r}")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value:  # NaN
            raise ValueError("Cannot normalize NaN PID")
        if value.is_integer():
            return str(int(value))
        return str(value)
    text = str(value).strip()
    if not text:
        raise ValueError("Empty PID string")
    if text.lower().startswith("pid_"):
        text = text[4:].strip()
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]
    if text.isdigit():
        text = str(int(text))
    return text
