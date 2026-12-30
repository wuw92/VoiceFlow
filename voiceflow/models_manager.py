# coding: utf-8
"""Product-grade RuntimeManager (CPU / Vulkan auto-selection) and ModelManager (multi-mirror resumable downloads)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import urllib.error
import urllib.request
import zipfile

from voiceflow import MODELS_DIR, RUNTIME_DIR
from voiceflow.config import SUPPORTED_ENGINES, detect_hardware
from voiceflow.logging_setup import logger

# Official release asset registry (ordered mirrors: optional custom env -> official)
LLAMA_CPP_RELEASE_TAG = "b10621"


def _github_release_urls(raw_url: str) -> tuple[str, ...]:
    """Build ordered URLs for GitHub Release assets: optional VOICEFLOW_GITHUB_MIRROR -> official."""
    urls: List[str] = []
    custom = os.environ.get("VOICEFLOW_GITHUB_MIRROR", "").strip()
    if custom:
        urls.append(custom.rstrip("/") + "/" + raw_url)
    if raw_url not in urls:
        urls.append(raw_url)
    return tuple(urls)


@dataclass(frozen=True)
class AssetSpec:
    id: str
    title: str
    description: str
    kind: str  # "runtime" | "vad" | "asr"
    target_dir: Path
    required_files: tuple[str, ...]
    approx_mb: int
    urls: tuple[str, ...]
    archive_format: str = "raw"  # "raw" | "zip" | "tar.bz2"
    filename: str = ""           # for raw single-file assets


def build_asset_catalog(
    models_dir: Path = MODELS_DIR,
    runtime_dir: Path = RUNTIME_DIR,
    llama_backend: str = "cpu",
) -> Dict[str, AssetSpec]:
    """Build catalog with adaptive CPU vs Vulkan llama.cpp runtime."""
    backend = "vulkan" if llama_backend == "vulkan" else "cpu"
    llama_zip = (
        f"llama-{LLAMA_CPP_RELEASE_TAG}-bin-win-vulkan-x64.zip"
        if backend == "vulkan"
        else f"llama-{LLAMA_CPP_RELEASE_TAG}-bin-win-cpu-x64.zip"
    )
    llama_base = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_RELEASE_TAG}/{llama_zip}"

    specs = [
        AssetSpec(
            id="llama_runtime",
            title=f"llama.cpp 运行时 ({'Vulkan GPU 加速' if backend == 'vulkan' else 'CPU'})",
            description="官方预编译 C++ 推理引擎，无需安装 CUDA Toolkit" if backend == "vulkan" else "官方预编译 CPU C++ 推理引擎",
            kind="runtime",
            target_dir=runtime_dir / "llama",
            required_files=("llama.dll", "ggml.dll", "ggml-base.dll"),
            approx_mb=42 if backend == "vulkan" else 38,
            urls=_github_release_urls(llama_base),
            archive_format="zip",
        ),
        AssetSpec(
            id="silero_vad",
            title="Silero VAD 语音断句模型",
            description="实时精准意群切分（必装，仅 2MB）",
            kind="vad",
            target_dir=models_dir,
            required_files=("silero_vad.onnx",),
            approx_mb=2,
            urls=(
                "https://hf-mirror.com/onnx-community/silero-vad/resolve/main/onnx/model.onnx",
                "https://huggingface.co/onnx-community/silero-vad/resolve/main/onnx/model.onnx",
                "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx",
            ),
            archive_format="raw",
            filename="silero_vad.onnx",
        ),
        AssetSpec(
            id="qwen3_asr",
            title="Qwen3-ASR",
            description="中英混写高准确率（1.3 GB）",
            kind="asr",
            target_dir=models_dir / "Qwen3-ASR-1.7B",
            required_files=(
                "qwen3_asr_encoder_frontend.onnx",
                "qwen3_asr_encoder_backend.onnx",
                "qwen3_asr_llm.gguf",
            ),
            approx_mb=1345,
            urls=_github_release_urls(
                "https://github.com/HaujetZhao/CapsWriter-Offline/releases/download/models/Qwen3-ASR-1.7B-q4_k.zip"
            ),
            archive_format="zip",
        ),
        AssetSpec(
            id="fun_asr_nano",
            title="Fun-ASR-Nano",
            description="中英混合听写，均衡档（795 MB）",
            kind="asr",
            target_dir=models_dir / "Fun-ASR-Nano",
            required_files=(
                "Fun-ASR-Nano-Encoder-Adaptor.fp16.onnx",
                "Fun-ASR-Nano-CTC.fp16.onnx",
                "Fun-ASR-Nano-Decoder.q5_k.gguf",
                "tokens.txt",
            ),
            approx_mb=795,
            urls=_github_release_urls(
                "https://github.com/HaujetZhao/CapsWriter-Offline/releases/download/models/Fun-ASR-Nano-GGUF.zip"
            ),
            archive_format="zip",
        ),
        AssetSpec(
            id="x_asr",
            title="X-ASR",
            description="中英极速轻量（130 MB）",
            kind="asr",
            target_dir=models_dir / "X-ASR",
            required_files=(
                "encoder-epoch-99-avg-1.int8.onnx",
                "decoder-epoch-99-avg-1.onnx",
                "joiner-epoch-99-avg-1.int8.onnx",
                "tokens.txt",
            ),
            approx_mb=130,
            urls=_github_release_urls(
                "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03.tar.bz2"
            ),
            archive_format="tar.bz2",
        ),
    ]
    return {s.id: s for s in specs}


def _safe_extract_staged(
    archive_path: Path,
    target_dir: Path,
    required_files: tuple[str, ...],
    keep_exts: Optional[tuple[str, ...]] = None,
    archive_format: str = "zip",
) -> None:
    """
    Safely extract zip or tar.bz2 into a temporary staging directory first, validate all required files
    exist and are non-empty, then publish atomically into target_dir.
    """
    staging = target_dir.parent / f".staging_{target_dir.name}_{int(time.time() * 1000)}"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    staging_root = str(staging.resolve())

    def _safe_dest(raw_name: str) -> Optional[Path]:
        # Only take the basename (flat asset directories); reject traversal or hidden dotfiles
        if ".." in Path(raw_name).parts:
            raise RuntimeError(f"Unsafe archive path rejected: {raw_name}")
        name = Path(raw_name).name
        if not name or name.startswith("."):
            return None
        if keep_exts and not name.lower().endswith(keep_exts):
            return None
        dest = (staging / name).resolve()
        if not str(dest).startswith(staging_root):
            raise RuntimeError(f"Unsafe archive path rejected: {raw_name}")
        return dest

    try:
        if archive_format == "tar.bz2":
            with tarfile.open(archive_path, "r:bz2") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    dest = _safe_dest(member.name)
                    if dest is None:
                        continue
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    with src, open(dest, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
        else:
            with zipfile.ZipFile(archive_path, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    dest = _safe_dest(info.filename)
                    if dest is None:
                        continue
                    with zf.open(info, "r") as src, open(dest, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=1024 * 1024)

        missing = [f for f in required_files if not (staging / f).is_file() or (staging / f).stat().st_size == 0]
        if missing:
            raise RuntimeError(f"Archive missing required files: {missing}")

        target_dir.mkdir(parents=True, exist_ok=True)
        for item in staging.iterdir():
            if item.is_file():
                item.replace(target_dir / item.name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _download_with_resume(
    urls: tuple[str, ...],
    dest_file: Path,
    on_progress: Optional[Callable[[int, int], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    timeout: float = 30.0,
) -> Path:
    """Try ordered mirror URLs with strict Content-Length verification, mirror-safe resume, and atomic rename."""
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    part_file = dest_file.with_suffix(dest_file.suffix + ".part")
    meta_file = dest_file.with_suffix(dest_file.suffix + ".part.url")
    last_err: Optional[Exception] = None

    for url in urls:
        if cancel_event and cancel_event.is_set():
            raise RuntimeError("Download cancelled")
        try:
            # Discard partial file when switching mirrors so incompatible ranges never concatenate
            if part_file.is_file():
                prev_url = meta_file.read_text(encoding="utf-8", errors="ignore").strip() if meta_file.is_file() else ""
                if prev_url != url:
                    part_file.unlink(missing_ok=True)
            meta_file.write_text(url, encoding="utf-8")

            existing = part_file.stat().st_size if part_file.is_file() else 0
            headers = {"User-Agent": "VoiceFlow/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            req = urllib.request.Request(url, headers=headers)
            try:
                resp_ctx = urllib.request.urlopen(req, timeout=timeout)
            except urllib.error.HTTPError as he:
                # HTTP 416 (Range Not Satisfiable): stale/oversized .part file — drop it and restart from byte 0
                if he.code == 416 and existing > 0:
                    part_file.unlink(missing_ok=True)
                    existing = 0
                    req = urllib.request.Request(url, headers={"User-Agent": "VoiceFlow/1.0"})
                    resp_ctx = urllib.request.urlopen(req, timeout=timeout)
                else:
                    raise

            with resp_ctx as resp:
                status = getattr(resp, "status", 200)
                raw_cl = resp.headers.get("Content-Length")
                content_len = int(raw_cl) if (raw_cl and raw_cl.isdigit()) else 0

                if status == 206 and existing > 0:
                    mode = "ab"
                    expected_total = (existing + content_len) if content_len > 0 else 0
                    downloaded = existing
                else:
                    mode = "wb"
                    expected_total = content_len
                    downloaded = 0

                with open(part_file, mode) as fp:
                    while True:
                        if cancel_event and cancel_event.is_set():
                            raise RuntimeError("Download cancelled")
                        chunk = resp.read(512 * 1024)
                        if not chunk:
                            break
                        fp.write(chunk)
                        downloaded += len(chunk)
                        if on_progress:
                            on_progress(downloaded, expected_total)

            final_size = part_file.stat().st_size
            # Strict completeness check: never promote truncated responses
            if expected_total > 0 and final_size != expected_total:
                raise RuntimeError(f"Incomplete download: received {final_size} of {expected_total} bytes")
            if final_size < 1024:
                raise RuntimeError(f"Downloaded file unexpectedly small ({final_size} bytes)")

            part_file.replace(dest_file)
            meta_file.unlink(missing_ok=True)
            return dest_file
        except Exception as e:
            last_err = e
            logger.warning(f"[ModelManager] Mirror failed ({url}): {e}")
            continue

    raise RuntimeError(f"All mirrors failed for {dest_file.name}: {last_err}")


@dataclass
class DownloadState:
    asset_id: str
    status: str = "idle"      # "idle" | "downloading" | "extracting" | "done" | "error"
    downloaded_bytes: int = 0
    total_bytes: int = 0
    error: str = ""
    updated_at: float = field(default_factory=time.time)

    @property
    def percent(self) -> float:
        if self.status == "done":
            return 100.0
        if self.total_bytes <= 0:
            return 0.0
        return round(min(99.9, self.downloaded_bytes * 100.0 / self.total_bytes), 1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "status": self.status,
            "percent": self.percent,
            "downloaded_mb": round(self.downloaded_bytes / (1024 ** 2), 1),
            "total_mb": round(self.total_bytes / (1024 ** 2), 1),
            "error": self.error,
        }


class ModelManager:
    """Thread-safe asset inventory & background downloader for models and CPU/Vulkan runtimes."""

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        runtime_dir: Path = RUNTIME_DIR,
        on_asset_ready: Optional[Callable[[str], None]] = None,
    ):
        self.models_dir = models_dir
        self.runtime_dir = runtime_dir
        self.on_asset_ready = on_asset_ready
        self._lock = threading.Lock()
        self._states: Dict[str, DownloadState] = {}
        self._cancel = threading.Event()

    def _catalog(self, backend: Optional[str] = None) -> Dict[str, AssetSpec]:
        if backend is None:
            hw = detect_hardware()
            backend = hw.get("recommended_llama_backend", "cpu")
        return build_asset_catalog(self.models_dir, self.runtime_dir, llama_backend=backend)

    def _installed_runtime_backend(self) -> str:
        rdir = self.runtime_dir / "llama"
        if not all((rdir / f).is_file() for f in ("llama.dll", "ggml.dll", "ggml-base.dll")):
            return "missing"
        meta = rdir / "backend.json"
        if meta.is_file():
            try:
                b = str(json.loads(meta.read_text(encoding="utf-8")).get("backend", "cpu")).lower()
                if b == "vulkan":
                    return "vulkan" if (rdir / "ggml-vulkan.dll").is_file() else "cpu"
                return b
            except Exception:
                pass
        return "vulkan" if (rdir / "ggml-vulkan.dll").is_file() else "cpu"

    def is_installed(self, asset_id: str, backend: Optional[str] = None) -> bool:
        if asset_id == "llama_runtime":
            actual = self._installed_runtime_backend()
            if actual == "missing":
                return False
            if backend is not None:
                return actual == backend.lower()
            return True
        spec = self._catalog("cpu").get(asset_id)
        if spec is None:
            return False
        return all((spec.target_dir / f).is_file() and (spec.target_dir / f).stat().st_size > 0 for f in spec.required_files)

    def dependencies_for_engine(self, engine: str) -> List[str]:
        eng = (engine or "qwen3_asr").lower()
        if eng == "x_asr":
            return ["silero_vad", "x_asr"]
        if eng == "fun_asr_nano":
            return ["silero_vad", "llama_runtime", "fun_asr_nano"]
        return ["silero_vad", "llama_runtime", "qwen3_asr"]

    def asr_assets_ready(self, engine: str) -> bool:
        eng = (engine or "qwen3_asr").lower()
        req = [a for a in self.dependencies_for_engine(eng) if a != "silero_vad"]
        return all(self.is_installed(a) for a in req)

    def required_assets_for_config(self, cfg_dict: Dict[str, Any]) -> List[str]:
        asr_engine = (cfg_dict.get("asr") or {}).get("engine", "qwen3_asr")
        return self.dependencies_for_engine(asr_engine)

    def missing_assets_for_config(self, cfg_dict: Dict[str, Any]) -> List[str]:
        return [aid for aid in self.required_assets_for_config(cfg_dict) if not self.is_installed(aid)]

    def get_model_rows(
        self,
        *,
        active_engine: str,
        loading_engine: str = "",
        failed_engine: str = "",
        recommended_engine: str = "qwen3_asr",
    ) -> List[Dict[str, Any]]:
        """Unified product-facing model rows combining selection, download size, progress, and runtime state."""
        catalog = self._catalog()
        with self._lock:
            states = {k: v.to_dict() for k, v in self._states.items()}

        rows: List[Dict[str, Any]] = []
        for mid in SUPPORTED_ENGINES:
            spec = catalog[mid]
            deps = self.dependencies_for_engine(mid)
            missing = [d for d in deps if not self.is_installed(d)]
            missing_mb = sum(catalog[d].approx_mb for d in missing if d in catalog)
            installed = self.asr_assets_ready(mid) and not missing

            # Aggregate download state across this model's dependencies
            dep_states = [states.get(d) for d in deps if d in states]
            dl_status = "idle"
            dl_percent = 0.0
            dl_error = ""
            for st in dep_states:
                if st["status"] in ("downloading", "extracting"):
                    dl_status = st["status"]
                    dl_percent = st["percent"]
                    break
            if dl_status == "idle":
                if any(st["status"] == "queued" for st in dep_states):
                    dl_status = "queued"
                else:
                    err_st = next((st for st in dep_states if st["status"] == "error"), None)
                    if err_st and not installed:
                        dl_status = "error"
                        dl_error = err_st.get("error", "")

            if dl_status in ("queued", "downloading", "extracting"):
                row_state = dl_status
            elif dl_status == "error":
                row_state = "error"
            elif loading_engine == mid:
                row_state = "loading"
            elif active_engine == mid and installed:
                row_state = "active"
            elif failed_engine == mid and installed:
                row_state = "load_error"
            elif installed:
                row_state = "installed"
            else:
                row_state = "not_installed"

            rows.append({
                "id": mid,
                "title": spec.title,
                "description": spec.description,
                "recommended": mid == recommended_engine,
                "state": row_state,
                "percent": dl_percent,
                "download_mb": missing_mb if missing_mb > 0 else spec.approx_mb,
                "error": dl_error,
                "can_delete": installed and active_engine != mid and loading_engine != mid,
            })
        return rows

    def install_model(self, model_id: str) -> bool:
        """Download only the missing dependencies needed to activate a model."""
        deps = self.dependencies_for_engine(model_id)
        missing = [d for d in deps if not self.is_installed(d)]
        if not missing:
            return False
        return self.start_download(missing)

    def delete_model(self, model_id: str) -> bool:
        """Delete an inactive model's files while preserving shared Silero VAD and llama runtime."""
        if model_id not in SUPPORTED_ENGINES:
            return False
        spec = self._catalog().get(model_id)
        if spec is None or not spec.target_dir.is_dir():
            return False
        with self._lock:
            cur = self._states.get(model_id)
            if cur and cur.status in ("queued", "downloading", "extracting"):
                return False
            self._states.pop(model_id, None)
        shutil.rmtree(spec.target_dir, ignore_errors=True)
        return not spec.target_dir.exists()

    def start_download(self, asset_ids: List[str], backend: Optional[str] = None) -> bool:
        """Start background download; marks subsequent items as 'queued' until actually downloading."""
        catalog = self._catalog(backend)
        to_run: List[AssetSpec] = []
        with self._lock:
            for aid in asset_ids:
                spec = catalog.get(aid)
                if spec is None:
                    continue
                cur = self._states.get(aid)
                if cur and cur.status in ("queued", "downloading", "extracting"):
                    continue
                self._states[aid] = DownloadState(asset_id=aid, status="queued")
                to_run.append(spec)
        if not to_run:
            return False

        chosen_backend = backend or detect_hardware().get("recommended_llama_backend", "cpu")
        t = threading.Thread(
            target=self._run_batch,
            args=(to_run, chosen_backend),
            daemon=True,
            name="model-downloader",
        )
        t.start()
        return True

    def _run_batch(self, specs: List[AssetSpec], backend: str) -> None:
        for spec in specs:
            if self._cancel.is_set():
                break
            with self._lock:
                st = self._states.get(spec.id)
                if st:
                    st.status = "downloading"
            self._download_one(spec, backend)

    def _download_one(
        self,
        spec: AssetSpec,
        backend: str,
        on_progress_cb: Optional[Callable[[str, int, int], None]] = None,
    ) -> bool:
        def _progress(done: int, total: int) -> None:
            effective_total = total or (spec.approx_mb * 1024 * 1024)
            with self._lock:
                st = self._states.get(spec.id)
                if st:
                    st.downloaded_bytes = done
                    st.total_bytes = effective_total
                    st.updated_at = time.time()
            if on_progress_cb is not None:
                try:
                    on_progress_cb(spec.id, done, effective_total)
                except Exception:
                    pass

        try:
            logger.info(f"[ModelManager] Starting download: {spec.id} ({spec.approx_mb} MB)")
            if spec.archive_format == "raw":
                dest = spec.target_dir / spec.filename
                _download_with_resume(spec.urls, dest, on_progress=_progress, cancel_event=self._cancel)
            else:
                ext = ".tar.bz2" if spec.archive_format == "tar.bz2" else ".zip"
                tmp_arch = self.models_dir / f".download_{spec.id}{ext}"
                try:
                    _download_with_resume(spec.urls, tmp_arch, on_progress=_progress, cancel_event=self._cancel)
                    with self._lock:
                        self._states[spec.id].status = "extracting"
                    keep = (".dll",) if spec.kind == "runtime" else None
                    _safe_extract_staged(
                        tmp_arch,
                        spec.target_dir,
                        spec.required_files,
                        keep_exts=keep,
                        archive_format=spec.archive_format,
                    )
                finally:
                    try:
                        tmp_arch.unlink(missing_ok=True)
                    except Exception:
                        pass
                if spec.kind == "runtime":
                    (spec.target_dir / "backend.json").write_text(
                        json.dumps({"backend": backend, "tag": LLAMA_CPP_RELEASE_TAG}, indent=2),
                        encoding="utf-8",
                    )
                    detect_hardware(force_refresh=True)

            if not all((spec.target_dir / f).is_file() for f in spec.required_files):
                raise RuntimeError(f"Integrity check failed for {spec.id}: missing expected files")

            with self._lock:
                st = self._states[spec.id]
                st.status = "done"
                st.error = ""
            logger.info(f"[ModelManager] Asset ready: {spec.id}")
            if self.on_asset_ready:
                try:
                    self.on_asset_ready(spec.id)
                except Exception:
                    pass
            return True
        except Exception as e:
            logger.error(f"[ModelManager] Download failed for {spec.id}: {e}")
            with self._lock:
                st = self._states.get(spec.id) or DownloadState(asset_id=spec.id)
                st.status = "error"
                st.error = str(e)
                self._states[spec.id] = st
            return False

    def download_recommended_sync(
        self,
        model_id: Optional[str] = None,
        *,
        settings_path: Optional[Path] = None,
        on_asset_start: Optional[Callable[[AssetSpec], None]] = None,
        on_progress: Optional[Callable[[str, int, int], None]] = None,
    ) -> Dict[str, Any]:
        """Synchronously download missing assets for the explicit, configured, or recommended ASR engine."""
        from voiceflow.config import SETTINGS_PATH, load_config

        hw = detect_hardware()
        explicit = (model_id or "").strip().lower()
        cfg_file = settings_path if settings_path is not None else SETTINGS_PATH
        engine = explicit or (load_config(cfg_file).asr.engine if cfg_file.is_file() else hw.get("recommended_engine", "qwen3_asr"))
        if engine not in SUPPORTED_ENGINES:
            raise ValueError(f"Unknown model id: {engine!r}")
        backend = hw.get("recommended_llama_backend", "cpu")
        catalog = self._catalog(backend)

        missing = [
            aid for aid in self.dependencies_for_engine(engine)
            if not self.is_installed(aid, backend=backend if aid == "llama_runtime" else None)
        ]
        downloaded: List[str] = []
        failed: List[str] = []
        for aid in missing:
            spec = catalog.get(aid)
            if spec is None:
                continue
            with self._lock:
                self._states[aid] = DownloadState(asset_id=aid, status="downloading")
            if on_asset_start is not None:
                on_asset_start(spec)
            if self._download_one(spec, backend, on_progress_cb=on_progress):
                downloaded.append(aid)
            else:
                failed.append(aid)

        return {
            "ok": not failed,
            "engine": engine,
            "backend": backend,
            "already_ready": not missing,
            "downloaded": downloaded,
            "failed": failed,
        }

    def shutdown(self) -> None:
        self._cancel.set()


def _cli_main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Download recommended VoiceFlow models and runtime.")
    parser.add_argument("--model", default="", help="ASR model ID (qwen3_asr, fun_asr_nano, x_asr).")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    last_t, dirty = [0.0], [False]

    def _on_start(spec: AssetSpec) -> None:
        if not args.quiet:
            if dirty[0]:
                print("", flush=True)
                dirty[0] = False
            print(f"  -> Downloading {spec.title} (~{spec.approx_mb} MB)...", flush=True)
            last_t[0] = 0.0

    def _on_progress(aid: str, done: int, total: int) -> None:
        if args.quiet or (time.monotonic() - last_t[0] < 0.4):
            return
        last_t[0], dirty[0] = time.monotonic(), True
        pct = f"{min(100.0, done * 100.0 / total):5.1f}% ({done / 1048576:.1f}/{total / 1048576:.1f} MB)" if total > 0 else f"{done / 1048576:.1f} MB"
        print(f"\r     [{aid}] {pct}", end="", flush=True)

    try:
        res = ModelManager().download_recommended_sync(
            model_id=args.model or None, on_asset_start=_on_start, on_progress=_on_progress,
        )
    except ValueError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return 2

    if not args.quiet:
        if dirty[0]:
            print("", flush=True)
        if res["already_ready"]:
            print(f"[OK] Model assets already ready ({res['engine']}, runtime={res['backend']}).")
        elif res["ok"]:
            print(f"[OK] Downloaded assets for {res['engine']} ({res['backend']}): {', '.join(res['downloaded'])}")
        else:
            print(f"[WARN] Failed to download: {', '.join(res['failed'])}", file=sys.stderr)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(_cli_main())
