"""Small header fixtures exercise the CLI without downloading a model or running a GPU."""
import hashlib
import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tinygguf import cli, naming
from tinygguf.gguf_io import Header, KV, TensorInfo, T_STRING, T_UINT32, encode_header, read_header


def header(n=4):
    kvs = {key: KV(key, T_STRING if isinstance(v, str) else T_UINT32, v)
           for key, v in {"general.architecture": "test", "general.name": "Example Model",
                          "test.embedding_length": 8192, "test.block_count": n,
                          "test.attention.head_count": 256}.items()}
    return Header(3, kvs, [TensorInfo(f"blk.{i}.attn.weight", [256, 8], 17) for i in range(n)])


def payloads(path):
    with path.open("rb") as f:
        h = read_header(f)
        start = (f.tell() + 31) // 32 * 32
        # All test speed tensors are IQ2_XS, eight 74-byte blocks.
        out = {}
        for t in h.tensors:
            f.seek(start + t.offset)
            out[t.name] = f.read(8 * 74)
        return out


class CliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "model.gguf"
        self.src.write_bytes(encode_header(header()))
        self.out = self.root / "out.gguf"
        env = patch.dict(os.environ, HF_HUB_CACHE=str(self.root / "hub"))
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(naming._repo_files.cache_clear)

    def run_cli(self, *args, status=0):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            rc = cli.main(list(map(str, args)))
        self.assertEqual(rc, status, stderr.getvalue())
        return stdout.getvalue().splitlines(), stderr.getvalue()

    def test_strict_limit_and_actual_histogram(self):
        self.out.write_bytes(b"keep")
        args = [self.src, "--no-referee", "-o", self.out]
        _, err = self.run_cli(*args, "--strict-types", status=1)
        self.assertIn("embd=4096", err)
        self.assertEqual(self.out.read_bytes(), b"keep")
        _, err = self.run_cli(*args, "--embd", 4096)
        self.assertIn("types: Q8_0x4", err)
        with self.out.open("rb") as f:
            self.assertEqual(read_header(f).tensors[0].ggml_type, 8)

    def test_failed_speed_referee_preserves_destination(self):
        self.out.write_bytes(b"keep")
        def reject(path, _binary):
            self.assertTrue(any(next(iter(payloads(path).values()))))
            return "error", "rejected fixture"
        with patch.object(cli, "find_llama", return_value=Path("fake")), patch.object(cli, "check", reject):
            _, err = self.run_cli(self.src, "--speed", "-o", self.out, status=1)
        self.assertIn("rejected fixture", err)
        self.assertEqual(self.out.read_bytes(), b"keep")
        self.assertFalse(list(self.root.glob(".tinygguf-*")))

    def test_same_seed_and_shared_tensors_across_depths(self):
        args = [self.src, "--speed", "--no-referee", "-o", self.out]
        self.run_cli(*args)
        short, data = self.out.read_bytes(), payloads(self.out)
        self.run_cli(*args)
        self.assertEqual(short, self.out.read_bytes())
        self.run_cli(*args, "--layers", 4)
        longer = payloads(self.out)
        self.assertEqual(len(longer), 4)
        self.assertTrue(all(longer[k] == v for k, v in data.items()))
        self.run_cli(*args, "--seed", 1)
        self.assertNotEqual(data, payloads(self.out))

    def test_batch_continues_and_does_not_overwrite(self):
        dest = self.root / "generated"
        args = ["--batch", "-", "--out-dir", dest, "--speed", "--auto-name", "--no-referee"]
        with patch("sys.stdin", io.StringIO(f"# mixed specs\n{self.root}/missing\n{self.src}\n")):
            paths, _ = self.run_cli(*args, status=1)
        path = dest / "model-speed-L2.gguf"
        self.assertEqual(paths, [str(path)])
        path.write_bytes(b"keep")
        self.run_cli(self.src, *args[2:], status=1)
        self.assertEqual(path.read_bytes(), b"keep")

    def test_search_and_rename_split_once(self):
        a, b = [self.root / f"short-{i:05d}-of-00002.gguf" for i in (1, 2)]
        self.src.rename(a)
        b.write_bytes(encode_header(Header(3)))
        digest = hashlib.sha256(b.read_bytes()).hexdigest()
        entries = [{"path": "dir/Real-00002-of-00002.gguf", "size": b.stat().st_size,
                    "lfs": {"oid": digest}}]
        args = [a, b, "--search-hf"]
        with patch.object(naming, "_search", return_value=["org/repo"]) as search, \
             patch.object(naming, "iter_hf_files", return_value=entries):
            out, _ = self.run_cli(*args, "--speed", "--seed", 7, "--dry-run")
            self.assertEqual(out, ["Real-speed-L2-seed7.gguf"])
            search.assert_called_with("Example-Model")
            preview, _ = self.run_cli(*args, "--rename", "--dry-run")
            self.assertTrue(a.exists() and b.exists())
            actual, _ = self.run_cli(*args, "--rename")
        self.assertEqual(preview, actual)
        self.assertEqual([Path(p).name for p in actual], [p.name.replace("short", "Real") for p in (a, b)])
        self.assertEqual(Path(actual[1]).read_bytes(), encode_header(Header(3)))

    def test_invalid_shard_number_and_missing_siblings(self):
        bad = self.root / "test-00003-of-00002.gguf"
        bad.write_bytes(self.src.read_bytes())
        _, err = self.run_cli(bad, "--dry-run", status=1)
        self.assertIn("invalid shard number", err)
        h = header()
        h.kvs["split.count"] = KV("split.count", T_UINT32, 2)
        self.src.write_bytes(encode_header(h))
        _, err = self.run_cli(self.src, "--dry-run", status=1)
        self.assertIn("declares 2 shards", err)

    def test_rename_preview_detects_duplicate_destinations(self):
        other = self.root / "copy.gguf"
        other.write_bytes(self.src.read_bytes())
        with patch.object(cli, "local_name", return_value="same.gguf"):
            _, err = self.run_cli(self.src, other, "--rename", "--dry-run", status=1)
        self.assertIn("destination already exists", err)
        self.assertTrue(self.src.exists() and other.exists())
