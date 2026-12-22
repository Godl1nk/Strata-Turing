"""Video frame extraction for OpenAI/Qwen-VL `video_url` and `video` content parts.

Decodes frame lists, animated GIF/WebP/APNG (via Pillow), and MP4/WebM/MKV/MOV/AVI
via the best available backend on the host (ffmpeg, PyAV, OpenCV, or GStreamer).
No hard external dependencies: normal text/image requests never import or invoke this.
"""

from __future__ import annotations

import base64
import io
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from http.client import HTTPException
from pathlib import Path

VIDEO_URL_MAX = 128 << 20   # 128 MiB cap for video data/URLs
_SAFE_VIDEO_EXTS = frozenset({
    ".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v", ".gif", ".webp", ".png", ".apng",
})


def _safe_ext(raw_ext: str) -> str:
    ext = (raw_ext or "").lower()
    return ext if ext in _SAFE_VIDEO_EXTS else ".mp4"


def default_max_frames() -> int:
    try:
        v = int(os.environ.get("STRATA_VIDEO_MAX_FRAMES") or 16)
        return max(1, min(v, 128))
    except ValueError:
        return 16


def default_fps() -> float:
    try:
        v = float(os.environ.get("STRATA_VIDEO_FPS") or 1.0)
        return max(0.1, min(v, 30.0))
    except ValueError:
        return 1.0


def default_frame_tokens() -> int:
    try:
        v = int(os.environ.get("STRATA_VIDEO_FRAME_TOKENS") or 256)
        return max(64, min(v, 4096))
    except ValueError:
        return 256


def _sample_indices(total: int, cap: int) -> list[int]:
    if total <= cap:
        return list(range(total))
    if cap <= 1:
        return [0]
    return [round(i * (total - 1) / (cap - 1)) for i in range(cap)]


def _network_path(path: str) -> bool:
    return path.startswith(("\\\\", "//"))


def load_video_bytes(source: str) -> tuple[bytes, str]:
    """Return (raw_bytes, suffix_hint) for a data: URL, http(s) URL, or local file path."""
    if source.startswith("data:"):
        try:
            header, payload = source.split(",", 1)
            raw = base64.b64decode(payload)
        except (IndexError, ValueError) as e:
            raise ValueError(f"the video's data: URL could not be read ({e})") from None
        if len(raw) > VIDEO_URL_MAX:
            raise ValueError(f"the video is over {VIDEO_URL_MAX >> 20} MiB")
        mime = header[5:].split(";", 1)[0].lower()
        ext = {
            "video/mp4": ".mp4", "video/webm": ".webm", "video/quicktime": ".mov",
            "video/x-matroska": ".mkv", "video/x-msvideo": ".avi",
            "image/gif": ".gif", "image/webp": ".webp", "image/apng": ".png",
        }.get(mime, ".mp4")
        return raw, ext
    if source.startswith(("http://", "https://")):
        too_big = f"the video URL's file is over {VIDEO_URL_MAX >> 20} MiB"
        try:
            with urllib.request.urlopen(urllib.request.Request(source, headers={"User-Agent": "strata"}), timeout=60) as r:
                size = r.headers.get("Content-Length") or ""
                if size.isdigit() and int(size) > VIDEO_URL_MAX:
                    raise ValueError(too_big)
                data = r.read(VIDEO_URL_MAX + 1)
        except (OSError, HTTPException) as e:
            raise ValueError(f"the video URL could not be read: {e}") from None
        if len(data) > VIDEO_URL_MAX:
            raise ValueError(too_big)
        ext = _safe_ext(Path(source.split("?", 1)[0]).suffix)
        return data, ext
    path = source[7:] if source.startswith("file://") else source
    host = re.split(r"[/\\]", path, maxsplit=1)[0] if source.startswith("file://") else ""
    if _network_path(path) or host and not re.fullmatch(r"[A-Za-z]:|localhost", host, re.IGNORECASE):
        raise ValueError("a video file must be on this computer: network paths are not read")
    if path and os.path.isfile(path):
        st = os.stat(path)
        if st.st_size > VIDEO_URL_MAX:
            raise ValueError(f"the video file is over {VIDEO_URL_MAX >> 20} MiB")
        try:
            return Path(path).read_bytes(), _safe_ext(Path(path).suffix)
        except OSError as e:
            raise ValueError(f"the video could not be read from {path} ({e})") from None
    raise ValueError("a video must be a data: URL, an http(s) URL, a local file path, or a list of frame URLs")


def _try_pillow_animated(raw: bytes, max_frames: int) -> list[bytes] | None:
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(io.BytesIO(raw)) as im:
            n = getattr(im, "n_frames", 1) or 1
            idxs = _sample_indices(n, max_frames)
            frames: list[bytes] = []
            for idx in idxs:
                im.seek(idx)
                rgb = im.convert("RGB")
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=92)
                frames.append(buf.getvalue())
            return frames or None
    except Exception:  # noqa: BLE001 - not a Pillow-readable image/animation
        return None


def _probe_duration_ffprobe(in_path: Path) -> float:
    exe = shutil.which("ffprobe")
    if not exe:
        return 0.0
    try:
        r = subprocess.run(
            [
                exe, "-v", "error",
                "-protocol_whitelist", "file",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(in_path),
            ],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10, check=False,
        )
        if r.returncode == 0:
            v = float(r.stdout.decode("utf-8", errors="ignore").strip() or "0")
            if v > 0.0:
                return v
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return 0.0


def _try_ffmpeg(in_path: Path, out_dir: Path, fps: float, max_frames: int) -> list[bytes] | None:
    exe = shutil.which("ffmpeg")
    if not exe:
        return None
    dur = _probe_duration_ffprobe(in_path)
    eff_fps = fps
    if dur > 0.0 and dur * fps > max_frames:
        eff_fps = max(1e-4, float(max_frames) / dur)
    pattern = str(out_dir / "f_%05d.jpg")
    cmd = [
        exe, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-protocol_whitelist", "file",
        "-i", str(in_path),
        "-vf", f"fps={eff_fps:.6f}",
        "-frames:v", str(max(max_frames * 2, max_frames + 4)),
        "-q:v", "2",
        pattern,
    ]
    try:
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    files = sorted(out_dir.glob("f_*.jpg"))
    if not files:
        return None
    return [files[i].read_bytes() for i in _sample_indices(len(files), max_frames)]


def _try_pyav(raw: bytes, fps: float, max_frames: int) -> list[bytes] | None:
    try:
        import av
    except ImportError:
        return None
    try:
        container = av.open(io.BytesIO(raw))
        stream = container.streams.video[0]
        src_fps = float(stream.average_rate) if stream.average_rate else 30.0
        total_frames = int(stream.frames or 0)
        if total_frames <= 0 and container.duration:
            dur_s = float(container.duration) / 1_000_000.0
            if dur_s > 0.0:
                total_frames = max(1, round(dur_s * src_fps))
        step = max(1, round(src_fps / max(fps, 0.1)))
        if total_frames > 0 and (total_frames / step) > max_frames:
            step = max(step, total_frames // max_frames)
        all_imgs: list[bytes] = []
        keep_cap = max(max_frames * 2, 32)
        deadline = time.monotonic() + 60.0
        for idx, frame in enumerate(container.decode(video=0)):
            if time.monotonic() > deadline:
                container.close()
                return None
            if idx % step == 0:
                buf = io.BytesIO()
                frame.to_image().convert("RGB").save(buf, format="JPEG", quality=92)
                all_imgs.append(buf.getvalue())
                if len(all_imgs) >= keep_cap:
                    # Uniformly decimate in place when container duration wasn't known upfront
                    all_imgs = all_imgs[::2]
                    step *= 2
        container.close()
        if not all_imgs:
            return None
        return [all_imgs[i] for i in _sample_indices(len(all_imgs), max_frames)]
    except Exception:  # noqa: BLE001
        return None


def _try_cv2(in_path: Path, fps: float, max_frames: int) -> list[bytes] | None:
    try:
        import cv2
    except ImportError:
        return None
    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        return None
    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frames: list[bytes] = []
        if n_total > 0:
            dur = n_total / max(src_fps, 0.1)
            want = max(1, min(max_frames, round(dur * fps))) if dur > 0 else max_frames
            targets = _sample_indices(n_total, want)
            for fidx in targets:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(fidx))
                ok, img = cap.read()
                if not ok:
                    continue
                ok_enc, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if ok_enc:
                    frames.append(buf.tobytes())
            if frames:
                return frames
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
        step = max(1, round(src_fps / max(fps, 0.1)))
        keep_cap = max(max_frames * 2, 32)
        idx = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if idx % step == 0:
                ok_enc, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if ok_enc:
                    frames.append(buf.tobytes())
                    if len(frames) >= keep_cap:
                        frames = frames[::2]
                        step *= 2
            idx += 1
        if not frames:
            return None
        return [frames[i] for i in _sample_indices(len(frames), max_frames)]
    finally:
        cap.release()


def _try_gstreamer(in_path: Path, out_dir: Path, fps: float, max_frames: int) -> list[bytes] | None:
    exe = shutil.which("gst-launch-1.0")
    if not exe:
        return None
    dur = _probe_duration_ffprobe(in_path)
    eff_fps = fps
    if dur > 0.0 and dur * fps > max_frames:
        eff_fps = max(1e-2, float(max_frames) / dur)
    num = max(1, round(eff_fps * 100))
    den = 100
    loc = str(out_dir / "g_%05d.jpg")
    cmd = [
        exe, "-q",
        "filesrc", f"location={in_path}",
        "!", "decodebin",
        "!", "videoconvert",
        "!", "videorate",
        "!", f"video/x-raw,framerate={num}/{den}",
        "!", "jpegenc", "quality=92",
        "!", "multifilesink", f"location={loc}",
    ]
    try:
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    files = sorted(out_dir.glob("g_*.jpg"))
    if not files:
        return None
    return [files[i].read_bytes() for i in _sample_indices(len(files), max_frames)]


def extract_frames(source: str | list, *, fps: float | None = None, max_frames: int | None = None) -> list[bytes | str]:
    """Decode a video source into a list of image frame bytes (or frame URL strings for list inputs)."""
    server_cap = default_max_frames()
    req_cap = int(max_frames) if max_frames is not None and int(max_frames) > 0 else server_cap
    cap = max(1, min(req_cap, server_cap))
    rate = float(fps if fps is not None and fps > 0 else default_fps())

    if isinstance(source, list):
        items: list[str] = []
        for entry in source:
            if isinstance(entry, str) and entry:
                items.append(entry)
            elif isinstance(entry, dict):
                iu = entry.get("image_url")
                url = (iu.get("url") if isinstance(iu, dict) else iu) or entry.get("url") or entry.get("source")
                if isinstance(url, str) and url:
                    items.append(url)
        if not items:
            raise ValueError("video frame list is empty")
        return [items[i] for i in _sample_indices(len(items), cap)]

    if not isinstance(source, str) or not source:
        raise ValueError("video source must be a URL, file path, data: URI, or list of frame URLs")

    raw, ext = load_video_bytes(source)

    # Fast in-memory path for animated GIF / WebP / APNG
    if ext in (".gif", ".webp", ".png", ".apng") or raw[:6] in (b"GIF87a", b"GIF89a") or (raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"):
        pil_frames = _try_pillow_animated(raw, cap)
        if pil_frames:
            return pil_frames

    # Try PyAV in memory before writing temp file
    av_frames = _try_pyav(raw, rate, cap)
    if av_frames:
        return av_frames

    # Temp dir (prefer /dev/shm when writable on Linux)
    tmp_base = "/dev/shm" if (os.name != "nt" and os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)) else None
    with tempfile.TemporaryDirectory(prefix="strata-vid-", dir=tmp_base) as td:
        tdp = Path(td)
        in_path = tdp / f"in{ext}"
        in_path.write_bytes(raw)
        for fn in (
            lambda: _try_ffmpeg(in_path, tdp, rate, cap),
            lambda: _try_cv2(in_path, rate, cap),
            lambda: _try_gstreamer(in_path, tdp, rate, cap),
        ):
            out = fn()
            if out:
                return out

    # Final fallback: try Pillow in case a video_url actually carried a GIF/WebP without extension
    pil_frames = _try_pillow_animated(raw, cap)
    if pil_frames:
        return pil_frames

    raise ValueError("video input could not be decoded: install ffmpeg, gstreamer (decodebin + jpegenc), pyav, or opencv-python")
