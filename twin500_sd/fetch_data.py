"""Idempotent downloader and SHA-256 manifest builder for pinned Twin-2K-500 assets."""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Iterable

from .constants import (
    DATASETS_DIR,
    MEGA_STUDY_DATA_DIR,
    MEGA_STUDY_HF_COMMIT,
    MEGA_STUDY_HF_REPO,
    PERSONA_CHUNK_FILES,
    PERSONA_CHUNKS_DIR,
    PERSONA_HF_COMMIT,
    PERSONA_HF_REPO,
    REF_DIR,
    STUDIES,
    UPSTREAM_DIR,
    UPSTREAM_REPO_COMMIT,
    UPSTREAM_REPO_TARBALL_URL,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "llme-twin500-sd/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)
    return dest


def fetch_upstream_repo(force: bool = False) -> Path:
    marker = UPSTREAM_DIR / ".commit"
    if not force and marker.is_file() and marker.read_text(encoding="utf-8").strip() == UPSTREAM_REPO_COMMIT:
        return UPSTREAM_DIR

    tar_path = REF_DIR / "upstream" / f"Twin-2K-500-Mega-Study-{UPSTREAM_REPO_COMMIT}.tar.gz"
    if force or not tar_path.is_file():
        print(f"Downloading upstream repo archive {UPSTREAM_REPO_COMMIT[:12]}...", flush=True)
        download_file(UPSTREAM_REPO_TARBALL_URL, tar_path)

    extract_tmp = REF_DIR / "upstream" / "_extract_tmp"
    if extract_tmp.exists():
        shutil.rmtree(extract_tmp)
    extract_tmp.mkdir(parents=True, exist_ok=True)

    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(extract_tmp)

    subdirs = [p for p in extract_tmp.iterdir() if p.is_dir()]
    if len(subdirs) != 1:
        raise RuntimeError(f"Expected 1 root dir in tarball, found {subdirs}")

    if UPSTREAM_DIR.exists():
        shutil.rmtree(UPSTREAM_DIR)
    subdirs[0].rename(UPSTREAM_DIR)
    shutil.rmtree(extract_tmp)
    marker.write_text(UPSTREAM_REPO_COMMIT + "\n", encoding="utf-8")
    print(f"Extracted upstream repo to {UPSTREAM_DIR}", flush=True)
    return UPSTREAM_DIR


def hf_resolve_url(repo: str, commit: str, rel_path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/{commit}/{rel_path}"


def fetch_datasets(studies: Iterable[str], force: bool = False) -> Path:
    selected = list(studies)
    for s in selected:
        if s not in STUDIES:
            raise ValueError(f"Unknown study '{s}'. Valid studies: {', '.join(STUDIES)}")

    manifest_path = DATASETS_DIR / "manifest.json"
    manifest: dict[str, object] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    persona_hashes: dict[str, str] = dict(manifest.get("persona_chunks", {}))  # type: ignore[arg-type]
    PERSONA_CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    for rel in PERSONA_CHUNK_FILES:
        dest = DATASETS_DIR / "Twin-2K-500" / rel
        if force or not dest.is_file():
            url = hf_resolve_url(PERSONA_HF_REPO, PERSONA_HF_COMMIT, rel)
            print(f"Downloading {rel}...", flush=True)
            download_file(url, dest)
        persona_hashes[Path(rel).name] = sha256_file(dest)

    study_hashes: dict[str, str] = dict(manifest.get("study_parquets", {}))  # type: ignore[arg-type]
    MEGA_STUDY_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for study in selected:
        fname = f"{study}-00000-of-00001.parquet"
        rel = f"data/{fname}"
        dest = MEGA_STUDY_DATA_DIR / fname
        if force or not dest.is_file():
            url = hf_resolve_url(MEGA_STUDY_HF_REPO, MEGA_STUDY_HF_COMMIT, rel)
            print(f"Downloading {study} parquet...", flush=True)
            download_file(url, dest)
        study_hashes[study] = sha256_file(dest)

    tar_path = REF_DIR / "upstream" / f"Twin-2K-500-Mega-Study-{UPSTREAM_REPO_COMMIT}.tar.gz"
    new_manifest = {
        "upstream_repo": {
            "commit": UPSTREAM_REPO_COMMIT,
            "tarball_sha256": sha256_file(tar_path) if tar_path.is_file() else None,
        },
        "persona_dataset": {
            "repo": PERSONA_HF_REPO,
            "commit": PERSONA_HF_COMMIT,
        },
        "mega_study_dataset": {
            "repo": MEGA_STUDY_HF_REPO,
            "commit": MEGA_STUDY_HF_COMMIT,
        },
        "persona_chunks": persona_hashes,
        "study_parquets": study_hashes,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(new_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path


def fetch_all(studies: Iterable[str], force: bool = False) -> None:
    fetch_upstream_repo(force=force)
    manifest_path = fetch_datasets(studies, force=force)
    print(f"Fetch complete. Manifest: {manifest_path}", flush=True)
