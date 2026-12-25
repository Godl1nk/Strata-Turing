import os, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from serve import cache_drop


class CacheDrop(unittest.TestCase):
    def test_default_off(self):
        self.assertFalse(cache_drop.enabled({}))
        self.assertFalse(cache_drop.enabled({"STRATA_DROP_CACHE_ON_EXIT": "0"}))

    @unittest.skipIf(os.name == "nt", "POSIX only")
    def test_on(self):
        self.assertTrue(cache_drop.enabled({"STRATA_DROP_CACHE_ON_EXIT": "1"}))

    def test_files_and_advise(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "a.gguf").write_bytes(b"x")
            os.mkdir(os.path.join(d, "sub"))
            Path(d, "sub", "b.bin").write_bytes(b"y")
            self.assertEqual(len(cache_drop.model_files([d, "/no/such", None])), 2)
            seen = []
            self.assertEqual(cache_drop.drop([d], advise=lambda fd, o, n, how: seen.append(how)), 2)
            self.assertEqual(len(seen), 2)

    def test_not_while_engine_runs_or_not_opted_in(self):
        with tempfile.TemporaryDirectory() as d:
            env = {"STRATA_DROP_CACHE_ON_EXIT": "1"}
            calls = []
            run = lambda *a: calls.append(1)
            alive = SimpleNamespace(proc=SimpleNamespace(poll=lambda: None), spawn=("e", ["--native", d]), model_path=d)
            self.assertEqual(cache_drop.drop_after_exit(alive, env, run), 0)
            gone = SimpleNamespace(proc=SimpleNamespace(poll=lambda: 0), spawn=("e", ["--native", d]), model_path=d)
            self.assertEqual(cache_drop.drop_after_exit(gone, {}, run), 0)
            self.assertEqual(calls, [])

    def test_every_shard_and_only_this_model(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("m-00001-of-00002.gguf", "m-00002-of-00002.gguf", "other-00002-of-00002.gguf", "mtp.gguf", "v.gguf"):
                Path(d, name).write_bytes(b"x")
            first = os.path.join(d, "m-00001-of-00002.gguf")
            self.assertEqual([Path(f).name for f in cache_drop.model_files([first, first])],
                             ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"])
            gone = SimpleNamespace(proc=SimpleNamespace(poll=lambda: 0), model_path=first,
                                   spawn=("e", ["--model", first, "--mtp-gguf", os.path.join(d, "mtp.gguf")]))
            calls = []
            if os.name != "nt":
                n = cache_drop.drop_after_exit(gone, {"STRATA_DROP_CACHE_ON_EXIT": "1"}, lambda *a: calls.append(1),
                                               extra=[os.path.join(d, "v.gguf"), None])
                self.assertEqual((n, len(calls)), (4, 4))


if __name__ == "__main__":
    unittest.main()
