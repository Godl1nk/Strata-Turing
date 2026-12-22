"""Unit tests for video_url parsing, animated frame extraction, and VENCB batching."""

from __future__ import annotations

import base64
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SERVE_ROOT = Path(__file__).resolve().parent.parent
if str(SERVE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVE_ROOT))

from serve import frontend, server, video  # noqa: E402


def _make_gif(n_frames: int = 6, size=(32, 32)) -> bytes:
    from PIL import Image
    imgs = [Image.new("RGB", size, (i * 40 % 255, 80, 120)) for i in range(n_frames)]
    buf = io.BytesIO()
    imgs[0].save(buf, format="GIF", save_all=True, append_images=imgs[1:], duration=100, loop=0)
    return buf.getvalue()


def _make_png(color=(10, 20, 30), size=(32, 32)) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class VideoAndVencBatchTests(unittest.TestCase):
    def test_frontend_parses_video_url_and_frame_list(self):
        msgs, _, _ = frontend.openai_to_messages({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "video_url", "video_url": {"url": "data:image/gif;base64,AAAA", "fps": 2.0, "max_frames": 4}},
                    {"type": "video", "video": ["data:image/png;base64,AA==", "data:image/png;base64,BB=="]},
                ],
            }]
        })
        parts = msgs[0]["content"]
        self.assertEqual(parts[0], {"type": "text", "text": "describe"})
        self.assertEqual(parts[1]["type"], "video")
        self.assertEqual(parts[1]["source"], "data:image/gif;base64,AAAA")
        self.assertEqual(parts[1]["fps"], 2.0)
        self.assertEqual(parts[1]["max_frames"], 4)
        self.assertEqual(parts[2]["type"], "video")
        self.assertEqual(parts[2]["source"], ["data:image/png;base64,AA==", "data:image/png;base64,BB=="])
        self.assertEqual(len(frontend.videos_of(msgs)), 3)

    def test_extract_frames_animated_gif_and_list(self):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")
        gif = _make_gif(6)
        data_uri = "data:image/gif;base64," + base64.b64encode(gif).decode("ascii")
        frames = video.extract_frames(data_uri, max_frames=4)
        self.assertEqual(len(frames), 4)
        self.assertTrue(all(isinstance(f, bytes) and len(f) > 50 for f in frames))

        flist = [f"data:image/png;base64,{i}" for i in range(10)]
        sampled = video.extract_frames(flist, max_frames=4)
        self.assertEqual(sampled, [flist[0], flist[3], flist[6], flist[9]])

    def test_vision_encode_all_uses_venc_batch_and_fallback(self):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")

        with tempfile.TemporaryDirectory(prefix="strata-test-vb-") as td:
            v = object.__new__(server.Vision)
            v.dir = Path(td)
            v.lock = server.threading.RLock()
            v.cache = {}
            v.cache_batches = 0
            v.proc = None
            v.stopped = True
            v.max_tokens = 256

            batch_calls = []
            single_calls = []

            class FakeEngine:
                can_venc = True
                can_venc_batch = True

                def alive(self):
                    return True

                def venc_batch(self, pairs, max_tokens=0):
                    batch_calls.append((len(pairs), max_tokens))
                    for _, op in pairs:
                        Path(op).write_bytes(b"SVE1")
                    return "OKB 42 " + " ".join("64" for _ in pairs)

                def venc(self, ip, op, max_tokens=0):
                    single_calls.append((ip, max_tokens))
                    Path(op).write_bytes(b"SVE1")
                    return "OK 64 8 8 15"

            v.engine = FakeEngine()
            imgs = [_make_png((i * 50, 10, 20)) for i in range(4)]
            res = v.encode_all(imgs)
            self.assertEqual(len(res), 4)
            self.assertEqual([t for _, t in res], [64, 64, 64, 64])
            self.assertEqual(batch_calls, [(4, 256)])
            self.assertEqual(single_calls, [])

            # Second call hits cache with zero engine calls
            res2 = v.encode_all(imgs)
            self.assertEqual(res2, res)
            self.assertEqual(len(batch_calls), 1)

            # Fallback on ERR from VENCB
            v.cache.clear()
            v.engine.venc_batch = lambda pairs, max_tokens=0: "ERR transient"
            res3 = v.encode_all(imgs[:2], max_tokens_override=128)
            self.assertEqual([t for _, t in res3], [64, 64])
            self.assertEqual(len(single_calls), 2)
            self.assertEqual(single_calls[0][1], 128)

    def test_video_dict_frames_cap_and_timeout_fallback(self):
        with mock.patch.dict(os.environ, {"STRATA_VIDEO_MAX_FRAMES": "4"}):
            flist = [{"image_url": {"url": f"data:image/png;base64,{i}"}} for i in range(10)]
            sampled = video.extract_frames(flist, max_frames=64)
            self.assertEqual(len(sampled), 4)
            self.assertEqual(sampled[0], "data:image/png;base64,0")
            self.assertEqual(sampled[-1], "data:image/png;base64,9")
        self.assertEqual(video._safe_ext(".m3u8"), ".mp4")
        self.assertEqual(video._safe_ext(".MKV"), ".mkv")

        with tempfile.TemporaryDirectory(prefix="strata-vid-to-") as td:
            p = Path(td) / "in.mp4"
            p.write_bytes(b"fake")
            with mock.patch("shutil.which", return_value="ffmpeg"), \
                 mock.patch.object(video, "_probe_duration_ffprobe", return_value=0.0), \
                 mock.patch("subprocess.run", side_effect=video.subprocess.TimeoutExpired("ffmpeg", 60)):
                self.assertIsNone(video._try_ffmpeg(p, Path(td), 1.0, 4))

    def test_tool_video_bytes_and_per_item_caps(self):
        with tempfile.TemporaryDirectory(prefix="strata-test-caps-") as td:
            v = object.__new__(server.Vision)
            v.dir = Path(td)
            v.lock = server.threading.RLock()
            v.cache = {}
            v.cache_batches = 0
            v.proc = None
            v.stopped = True
            v.max_tokens = 1024
            v.normalize = lambda b: b
            v.load = lambda s: s.encode("utf-8") if isinstance(s, str) else s
            v.warn_if_over_limit = lambda nt: None

            seen_caps = []

            def fake_encode(src, keep=(), *, max_tokens_override=None, precomputed=None):
                data = precomputed[1] if precomputed is not None else v.normalize(src if isinstance(src, bytes) else v.load(src))
                key = precomputed[0] if precomputed is not None else (
                    server.hashlib.sha256(data).hexdigest()[:32] + (f"_m{int(max_tokens_override)}" if max_tokens_override is not None else "")
                )
                seen_caps.append(max_tokens_override)
                out = Path(td) / f"{key}.sve"
                out.write_bytes(b"SVE1")
                v.cache[key] = (out, max_tokens_override or 1024)
                return v.cache[key]

            v.encode = fake_encode

            svc = object.__new__(server.Service)
            svc.vision = v
            svc.offline = True
            svc.has_vision = lambda: True
            svc._turn = lambda cancel=None: server.contextlib.nullcontext()
            svc._vision_up = lambda: None

            msgs = [
                {"role": "user", "content": [
                    {"type": "image", "source": b"normal-img-bytes"},
                    {"type": "video", "source": ["frame0", "frame1"]},
                ]},
                {"role": "tool", "content": [
                    {"type": "image", "source": b"tool-video-frame-bytes", "max_tokens": 256},
                ]},
            ]
            with mock.patch.object(video, "extract_frames", return_value=[b"vf0", b"vf1"]):
                self.assertTrue(svc._expand_video_parts(msgs))
            # Tool message with raw bytes must not raise TypeError in _note_unreadable_tool_images
            svc._note_unreadable_tool_images(msgs)
            # Per-item caps: normal user image stays None, video frames keep 256 across rounds
            caps = svc._image_caps_of(msgs)
            self.assertEqual(caps, [None, 256, 256, 256])
            self.assertFalse(svc._expand_video_parts(msgs))
            self.assertEqual(svc._image_caps_of(msgs), [None, 256, 256, 256])

            imgs = frontend.images_of(msgs)
            v.engine = None
            res = v.encode_all(imgs, item_caps=caps)
            self.assertEqual([t for _, t in res], [1024, 256, 256, 256])
            self.assertTrue(v.all_cached(imgs, item_caps=caps))
            self.assertFalse(v.all_cached(imgs))

    def test_foreign_origin_blocks_dict_video_local_path_and_capped_img_key_distinct(self):
        # Dict video frames must unwrap in videos_of() so _no_local_images catches local paths from foreign origins
        msgs_bad, _, _ = frontend.openai_to_messages({
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "video",
                    "video": [{"image_url": {"url": "C:/Users/secret/x.png"}}],
                }],
            }]
        })
        self.assertEqual(frontend.videos_of(msgs_bad), ["C:/Users/secret/x.png"])

        msgs_ok, _, _ = frontend.openai_to_messages({
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "video",
                    "video": [{"image_url": {"url": "data:image/png;base64,AA=="}}],
                }],
            }]
        })
        self.assertEqual(frontend.videos_of(msgs_ok), ["data:image/png;base64,AA=="])

        # Verify _no_local_images rejects both local dict paths and non-string/unparseable entries on foreign origin
        svc = object.__new__(server.Service)
        svc.trusted_origins = set()
        hcls = server.make_handler(svc)
        h = object.__new__(hcls)
        h.headers = {"Origin": "https://evil.example", "Host": "127.0.0.1:8080"}
        with self.assertRaises(ValueError):
            h._no_local_images(msgs_bad)
        h._no_local_images(msgs_ok)  # data: URL allowed

        # Capped video frame stem `<hex>_m256` must produce a distinct valid 16-hex img_key from uncapped `<hex>`
        k_full = server._emb_img_key(Path("0123456789abcdef0123456789abcdef.sve"))
        k_cap = server._emb_img_key(Path("0123456789abcdef0123456789abcdef_m256.sve"))
        self.assertEqual(k_full, "0123456789abcdef")
        self.assertEqual(len(k_cap), 16)
        self.assertTrue(all(c in "0123456789abcdef" for c in k_cap))
        self.assertNotEqual(k_full, k_cap)

        # VENC timeout must invoke _silent() (ending desynced engine) rather than leaving stale queue replies
        eng = object.__new__(server.StrataEngine)
        eng.lines = server.queue.Queue()
        eng.proc = mock.MagicMock()
        eng.proc.poll.return_value = None
        eng.ended = False
        eng._exclusive_control = lambda: server.contextlib.nullcontext()
        eng.alive = lambda: True
        silent_called = []
        def fake_silent(what):
            silent_called.append(what)
            eng.ended = True
            return server.EngineSilent(what)
        eng._silent = fake_silent
        with self.assertRaises(server.EngineSilent):
            eng.venc("/tmp/a.img", "/tmp/a.sve", 0, timeout=0.05)
        self.assertEqual(len(silent_called), 1)
        self.assertTrue(eng.ended)

    def test_reasoning_spill_roundtrip_and_progress_reused_log(self):
        with tempfile.TemporaryDirectory(prefix="strata-rc-spill-") as td:
            p = server.reasoning_spill_path({"args": ["--spill-dir", td]}, {}, "NemoChonk-Nano-95B-A7B")
            self.assertIsNotNone(p)
            self.assertEqual(p.parent, Path(td))

            svc1 = object.__new__(server.Service)
            svc1.model = "NemoChonk-Nano-95B-A7B"
            svc1.recent_reasoning = server.collections.OrderedDict()
            svc1.reasoning_spill_path = p
            svc1.recent_reasoning["final answer"] = [("prompt tail", "deep thoughts")]
            self.assertTrue(svc1.save_recent_reasoning())
            self.assertTrue(p.is_file())

            # Different model ignores file cleanly
            svc_other = object.__new__(server.Service)
            svc_other.model = "OtherModel"
            svc_other.recent_reasoning = server.collections.OrderedDict()
            svc_other.reasoning_spill_path = p
            self.assertEqual(svc_other.load_recent_reasoning(), 0)

            # Matching model restores entries cleanly
            svc2 = object.__new__(server.Service)
            svc2.model = "NemoChonk-Nano-95B-A7B"
            svc2.recent_reasoning = server.collections.OrderedDict()
            svc2.reasoning_spill_path = p
            self.assertEqual(svc2.load_recent_reasoning(), 1)
            self.assertEqual(svc2.recent_reasoning["final answer"], [("prompt tail", "deep thoughts")])

        # _progress prints new vs reused counts when reused > 0
        svc_p = object.__new__(server.Service)
        svc_p.status_lock = server.threading.Lock()
        svc_p.status = {"started": server.time.time() - 2.0, "first_token": None, "prompt_tokens": 112261}
        svc_p.engine = mock.MagicMock(progress=(76470, 112261), reused=74422)
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            svc_p._progress(0.0, every=0.0)
        out = buf.getvalue()
        self.assertIn("2,048 of 37,839 new (74,422 reused)", out)


if __name__ == "__main__":
    unittest.main()
