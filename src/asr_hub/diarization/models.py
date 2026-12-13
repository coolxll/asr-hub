"""Model discovery and on-demand download helpers for ONNX speaker diarization."""

from __future__ import annotations

import os
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from asr_hub.config import DiarizationConfig

DEFAULT_DIARIZATION_CACHE_DIR = Path.home() / ".cache" / "asr-hub" / "diarization"

SEGMENTATION_DIR_NAME = "sherpa-onnx-pyannote-segmentation-3-0"
SEGMENTATION_MODEL_FILENAME = "model.onnx"
EMBEDDING_MODEL_FILENAME = "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"

_GITHUB_SEGMENTATION_TARBALL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
_GITHUB_EMBEDDING_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
)
_HF_SEGMENTATION_REL = "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/main/model.onnx"
_HF_EMBEDDING_REL = (
    "csukuangfj/speaker-embedding-models/resolve/main/"
    "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
)


@dataclass(slots=True)
class DiarizationModelPaths:
    """Resolved local paths to diarization ONNX models."""

    model_dir: Path
    segmentation_model: Path | None
    embedding_model: Path | None

    @property
    def has_segmentation(self) -> bool:
        return self.segmentation_model is not None and self.segmentation_model.is_file()

    @property
    def has_embedding(self) -> bool:
        return self.embedding_model is not None and self.embedding_model.is_file()

    @property
    def is_complete(self) -> bool:
        return self.has_segmentation and self.has_embedding


def resolve_diarization_model_dir(config: DiarizationConfig | None = None) -> Path:
    """Resolve diarization model directory from config, env var, or default cache."""
    if config is not None and config.model_dir:
        return Path(config.model_dir).expanduser()
    env_dir = os.environ.get("ASR_HUB_DIARIZATION__MODEL_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return DEFAULT_DIARIZATION_CACHE_DIR


def find_diarization_models(
    model_dir: Path | None = None,
    config: DiarizationConfig | None = None,
) -> DiarizationModelPaths:
    """Locate pre-existing ONNX segmentation and speaker-embedding models."""
    root = model_dir.expanduser() if model_dir is not None else resolve_diarization_model_dir(config)
    seg_path: Path | None = None
    emb_path: Path | None = None

    if root.is_dir():
        seg_candidates = [
            root / SEGMENTATION_DIR_NAME / SEGMENTATION_MODEL_FILENAME,
            root / "pyannote-segmentation-3-0" / SEGMENTATION_MODEL_FILENAME,
            root / "segmentation.onnx",
            root / SEGMENTATION_MODEL_FILENAME,
        ]
        for cand in seg_candidates:
            if cand.is_file() and cand.stat().st_size > 1024:
                seg_path = cand
                break
        if seg_path is None:
            for cand in sorted(root.rglob("*.onnx")):
                lower = str(cand).lower()
                if "segmentation" in lower or "pyannote" in lower:
                    if cand.stat().st_size > 1024:
                        seg_path = cand
                        break

        emb_candidates = [
            root / EMBEDDING_MODEL_FILENAME,
            root / "embedding.onnx",
        ]
        if config is not None and config.embedding_model:
            name = config.embedding_model
            if not name.endswith(".onnx"):
                name = f"{name}.onnx"
            emb_candidates.insert(0, root / name)

        for cand in emb_candidates:
            if cand.is_file() and cand.stat().st_size > 1024:
                emb_path = cand
                break
        if emb_path is None:
            for cand in sorted(root.rglob("*.onnx")):
                if cand == seg_path:
                    continue
                lower = cand.name.lower()
                if "campplus" in lower or "eres2net" in lower or "speaker" in lower or "embedding" in lower:
                    if cand.stat().st_size > 1024:
                        emb_path = cand
                        break

    return DiarizationModelPaths(
        model_dir=root,
        segmentation_model=seg_path,
        embedding_model=emb_path,
    )


def _download_file(urls: list[str], dest: Path, min_bytes: int = 100_000, timeout: float = 180.0) -> Path:
    """Download a file from the first working mirror using atomic write."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for url in urls:
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=dest.parent,
                prefix=f".{dest.name}.",
                suffix=".part",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                with httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as resp:
                    resp.raise_for_status()
                    written = 0
                    for chunk in resp.iter_bytes(chunk_size=1024 * 64):
                        if chunk:
                            tmp.write(chunk)
                            written += len(chunk)
            if written < min_bytes:
                raise RuntimeError(f"Downloaded file too small ({written} bytes < {min_bytes})")
            os.replace(tmp_path, dest)
            return dest
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
    raise RuntimeError(f"Failed to download {dest.name} from all sources: {'; '.join(errors)}")


def download_diarization_models(
    model_dir: Path | None = None,
    config: DiarizationConfig | None = None,
    *,
    force: bool = False,
    timeout: float = 180.0,
) -> DiarizationModelPaths:
    """Download default sherpa-onnx pyannote-segmentation + CAM++ models if missing."""
    root = model_dir.expanduser() if model_dir is not None else resolve_diarization_model_dir(config)
    root.mkdir(parents=True, exist_ok=True)
    existing = find_diarization_models(root, config)

    hf_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")

    # 1. Segmentation model
    if force or not existing.has_segmentation:
        seg_dest = root / SEGMENTATION_DIR_NAME / SEGMENTATION_MODEL_FILENAME
        hf_urls = [f"{hf_endpoint}/{_HF_SEGMENTATION_REL}"]
        if hf_endpoint != "https://huggingface.co":
            hf_urls.append(f"https://huggingface.co/{_HF_SEGMENTATION_REL}")
        try:
            _download_file(hf_urls, seg_dest, min_bytes=500_000, timeout=timeout)
        except Exception:
            # Fallback to official sherpa-onnx GitHub tarball
            tar_dest = root / f"{SEGMENTATION_DIR_NAME}.tar.bz2"
            _download_file([_GITHUB_SEGMENTATION_TARBALL], tar_dest, min_bytes=500_000, timeout=timeout)
            try:
                with tarfile.open(tar_dest, "r:bz2") as tf:
                    for member in tf.getmembers():
                        if member.isfile() and member.name.endswith("model.onnx"):
                            seg_dest.parent.mkdir(parents=True, exist_ok=True)
                            src_f = tf.extractfile(member)
                            if src_f is not None:
                                tmp_seg = seg_dest.with_suffix(".onnx.part")
                                tmp_seg.write_bytes(src_f.read())
                                os.replace(tmp_seg, seg_dest)
                                break
            finally:
                tar_dest.unlink(missing_ok=True)

    # 2. Speaker embedding model (CAM++)
    if force or not existing.has_embedding:
        emb_dest = root / EMBEDDING_MODEL_FILENAME
        emb_urls = [
            f"{hf_endpoint}/{_HF_EMBEDDING_REL}",
            _GITHUB_EMBEDDING_URL,
        ]
        if hf_endpoint != "https://huggingface.co":
            emb_urls.insert(1, f"https://huggingface.co/{_HF_EMBEDDING_REL}")
        _download_file(emb_urls, emb_dest, min_bytes=1_000_000, timeout=timeout)

    resolved = find_diarization_models(root, config)
    if not resolved.is_complete:
        raise RuntimeError(f"Diarization models still incomplete in {root}")
    return resolved
