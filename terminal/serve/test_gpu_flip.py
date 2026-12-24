"""STRATA_GPU_FLIP=1: which of two like cards comes first is drawn once per server start (serve.server.gpu_flip)."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server  # noqa: E402
from serve.server import child_env, gpu_flip, helper_gpus, layer_split_of, monitored_gpu  # noqa: E402

ON = {"STRATA_GPU_FLIP": "1"}
LIKE, VRAM = {0: 100.0, 1: 100.0}, {0: 22528, 1: 22528}
SPLIT = {"gpu": [0, 1], "layer_split": "24", "args": [], "env": ON}                       # a layer split
PEER = {"args": ["--peer-device", "1"], "env": ON}                                       # no "gpu": the engine sees every card
PINNED = {"gpu": [0, 1], "args": ["--gpus", "1", "--peer-device", "1"], "env": ON}       # both cards named, the second one a peer


def first(orders):
    return orders[0]


def swapped(orders):
    return orders[1]


def flip(cfg, pick, scores=LIKE, vrams=VRAM):
    return gpu_flip(cfg, scores, vrams, pick)


class GpuFlip(unittest.TestCase):
    def setUp(self):
        clean = {k: v for k, v in os.environ.items() if k not in ("STRATA_GPU_FLIP", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")}
        patch = mock.patch.dict(os.environ, clean, clear=True)
        patch.start()
        self.addCleanup(patch.stop)

    def test_off_by_default_and_the_driver_is_not_asked(self):
        with mock.patch.object(server, "gpu_speed_scores", side_effect=AssertionError("asked the driver")):
            for env in (None, {}, {"STRATA_GPU_FLIP": "0"}, {"STRATA_GPU_FLIP": ""}):
                cfg = {"gpu": [0, 1], "args": [], "env": env}
                out, line = gpu_flip(cfg)
                self.assertIs(out, cfg)
                self.assertIsNone(line)

    def test_the_engine_gets_the_drawn_order(self):
        for cfg in (SPLIT, PEER, PINNED):
            for pick, want in ((first, "0,1"), (swapped, "1,0")):
                before = repr(cfg)
                out, line = flip(cfg, pick)
                env = child_env(out)
                self.assertEqual((env["CUDA_DEVICE_ORDER"], env["CUDA_VISIBLE_DEVICES"]), ("PCI_BUS_ID", want), cfg)
                self.assertIn(f"card order {want}", line)
                self.assertEqual("(swapped" in line, pick is swapped)
                self.assertEqual(out["args"], cfg["args"])                # the engine's own numbers follow the roles
                self.assertEqual(layer_split_of(out), layer_split_of(cfg))
                self.assertEqual(repr(cfg), before)                       # the saved settings are never changed

    def test_an_automatic_split_keeps_the_drawn_order(self):
        with mock.patch.object(server, "gpu_speed_scores", side_effect=AssertionError("sorted again")):
            out, _ = flip({"gpu": [0, 1], "args": [], "env": ON}, swapped)
            self.assertEqual(child_env(out)["CUDA_VISIBLE_DEVICES"], "1,0")

    def test_the_monitor_follows(self):
        for cfg in (PEER, PINNED):
            out, _ = flip(cfg, swapped)
            env = child_env(out)
            self.assertEqual(monitored_gpu(server.gpu_list(out), env, "cuda"), 1)
            self.assertEqual(helper_gpus(out, env), [(0, "peer tier")])

    def test_both_orders_come_up(self):
        seen = {tuple(gpu_flip(SPLIT, LIKE, VRAM)[0]["gpu"]) for _ in range(200)}
        self.assertEqual(seen, {(0, 1), (1, 0)})

    def test_the_environment_turns_it_on_and_the_config_wins(self):
        os.environ["STRATA_GPU_FLIP"] = "1"
        self.assertEqual(flip({"gpu": [0, 1], "args": []}, swapped)[0]["gpu"], [1, 0])
        self.assertIsNone(flip({"gpu": [0, 1], "args": [], "env": {"STRATA_GPU_FLIP": "0"}}, swapped)[1])

    def test_what_keeps_its_order(self):
        roles = {"gpu_roles": {"0": "helper", "1": "main"}, "args": [], "env": ON}
        for cfg, why in ((roles, "Main card"),
                         ({**SPLIT, "backend": "hip"}, "NVIDIA"),
                         ({**SPLIT, "backend": "sycl"}, "NVIDIA"),
                         ({**SPLIT, "replicas": 2}, "replicas"),
                         ({**SPLIT, "split_serve": {"prefill_gpu": 0, "decode_gpu": 1}}, "split serving"),
                         ({**PEER, "args": ["--gpu", "0,1"]}, "--gpu"),
                         ({**PEER, "env": {**ON, "CUDA_VISIBLE_DEVICES": "0,1"}}, "CUDA_VISIBLE_DEVICES"),
                         ({**SPLIT, "vision": {"exe": "v", "cuda_device": 1}}, "picture reader"),
                         ({**SPLIT, "gpu": 0}, "not 1"),
                         ({**SPLIT, "gpu": [0, 1, 2]}, "not 3")):
            out, line = flip(cfg, swapped)
            self.assertIs(out, cfg)
            self.assertIn("stays as it is", line)
            self.assertIn(why, line)

    def test_the_persons_own_visible_list(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"
        self.assertIs(flip(PEER, swapped)[0], PEER)                       # it decides what the engine sees
        self.assertEqual(flip(SPLIT, swapped)[0]["gpu"], [1, 0])          # "gpu" in the config already wins over it

    def test_unlike_or_unread_cards(self):
        for scores, vrams, why in (({0: 100.0, 1: 110.0}, VRAM, "differ"), (LIKE, {0: 22528, 1: 11264}, "differ"),
                                   (LIKE, {}, "does not say"), ({0: 100.0}, VRAM, "does not say")):
            out, line = flip(SPLIT, swapped, scores, vrams)
            self.assertIs(out, SPLIT)
            self.assertIn(why, line)
        self.assertIs(flip(PEER, swapped, {}, {})[0], PEER)               # no driver answer, no card named
        self.assertEqual(flip(SPLIT, swapped, {0: 100.0, 1: 101.0})[0]["gpu"], [1, 0])      # 1% apart: the same card


if __name__ == "__main__":
    unittest.main()
