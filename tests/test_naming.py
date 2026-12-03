import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tinygguf import naming, source


def page(entries, link=""):
    r = io.BytesIO(json.dumps(entries).encode())
    r.headers = {"Link": link}
    return r


class TestNaming(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        env = patch.dict(os.environ, HF_HUB_CACHE=d.name)
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(naming._snapshots.cache_clear)
        self.addCleanup(naming._repo_files.cache_clear)
        self.oid = hashlib.sha256(b"small").hexdigest()
        self.local = self.root / "renamed.gguf"
        self.local.write_bytes(b"small")

    def snapshot(self, name):
        repo = self.root / "models--org--repo"
        blob = repo / "blobs" / self.oid
        blob.parent.mkdir(exist_ok=True, parents=True)
        blob.write_bytes(b"small")
        link = repo / "snapshots" / "abc" / name
        link.parent.mkdir(exist_ok=True, parents=True)
        link.symlink_to(blob)
        return link

    def test_snapshot_and_blob_need_no_hash(self):
        link = self.snapshot("sub/real.gguf")
        with patch.object(hashlib, "file_digest", side_effect=AssertionError):
            for item in [link, link.resolve()]:
                self.assertEqual(naming.local_name([str(item)], []), "real.gguf")

    def test_friendly_link_to_snapshot_outside_default_cache(self):
        link = self.snapshot("sub/real.gguf")
        alias = self.root / "alias.gguf"
        alias.symlink_to(link.relative_to(self.root))
        with patch.dict(os.environ, HF_HUB_CACHE=str(self.root / "other")):
            self.assertEqual(naming.local_name([str(alias)], [], require_match=True), "real.gguf")

    def test_hash_smallest_shard_only(self):
        big = self.root / "big.gguf"
        big.write_bytes(b"large shard")
        self.snapshot("real-00002-of-00002.gguf")
        with patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as digest:
            got = naming.local_name([str(big), str(self.local)], [], log=lambda _: None)
            self.assertEqual(got, "real-00002-of-00002.gguf")
            digest.assert_called_once()
            self.assertEqual(digest.call_args.args[0].name, str(self.local))

    def test_no_candidate_skips_read(self):
        self.snapshot("real.gguf")
        self.local.write_bytes(b"different size")
        with patch.object(hashlib, "file_digest", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "no matching"):
                naming.local_name([str(self.local)], [], require_match=True)

    def test_ambiguous_aliases_are_reported(self):
        self.snapshot("one.gguf")
        self.snapshot("two.gguf")
        logs = []
        self.assertEqual(naming.local_name([str(self.local)], [], logs.append), self.local.name)
        self.assertIn("ambiguous", logs[-1])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            naming.local_name([str(self.local)], [], logs.append, require_match=True)

    def test_paginated_lfs_lookup_once_per_repo(self):
        entry = {"type": "file", "path": "sub/canonical.gguf", "lfs": {"oid": self.oid, "size": 5}}
        pages = [page([{"type": "directory"}], '</next>; rel="next"'), page([entry])]
        with patch.object(source, "_req", side_effect=pages) as request:
            for _ in range(2):
                name = naming.local_name([str(self.local)], ["org/repo@refs/pr/2"], log=lambda _: None)
                self.assertEqual(name, "canonical.gguf")
            self.assertEqual(request.call_count, 2)
            self.assertIn("/tree/refs%2Fpr%2F2?", request.call_args_list[0].args[0])
            self.assertTrue(request.call_args.args[0].endswith("/next"))
