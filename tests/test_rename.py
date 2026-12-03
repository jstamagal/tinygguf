import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from tinygguf.rename import rename_local


class TestRename(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = [self.root / n for n in ("a.gguf", "b.gguf")]
        for p in self.src:
            p.write_text(p.name)
        self.dst = [self.root / f"model-{i:05d}-of-00002.gguf" for i in (1, 2)]
        self.name = "subdir/" + self.dst[1].name
        self.log = io.StringIO()
        self.enterContext(redirect_stderr(self.log))

    def rename(self, dry=False):
        return rename_local(list(map(str, self.src)), self.name, dry)

    def test_preview_and_rename_from_second_shard(self):
        inodes = [p.stat().st_ino for p in self.src]
        self.assertEqual(self.rename(dry=True), self.dst)
        for old, new in zip(self.src, self.dst):
            self.assertIn(f"{old} -> {new}", self.log.getvalue())
            self.assertTrue(old.exists())
            self.assertFalse(new.exists())
        self.assertEqual(self.rename(), self.dst)
        self.assertEqual([p.stat().st_ino for p in self.dst], inodes)
        self.assertFalse(any(p.exists() for p in self.src))
        self.assertEqual(rename_local(list(map(str, self.dst)), self.name, False), self.dst)

    def test_mismatch_and_collision_leave_inputs_alone(self):
        with self.assertRaises(ValueError):
            rename_local(list(map(str, self.src)), "model.gguf", False)
        self.dst[1].symlink_to("missing")
        with self.assertRaises(FileExistsError):
            self.rename()
        self.assertTrue(self.dst[1].is_symlink())
        self.assertFalse(self.dst[0].exists())
        self.assertTrue(all(p.exists() for p in self.src))

    def test_preserve_friendly_link_and_protect_cache(self):
        cache = self.root / "models--org--repo"
        blob = cache / "blobs/hash"
        snap = cache / "snapshots/rev/test.gguf"
        for p in (blob, snap):
            p.parent.mkdir(parents=True)
        blob.write_text("weights")
        snap.symlink_to("../../blobs/hash")
        alias = self.root / "alias"
        alias.symlink_to(snap.parent)
        for p in (blob, snap, alias / snap.name):
            with self.assertRaises(ValueError):
                rename_local([str(p)], self.name, False)
        friendly = self.root / "short.gguf"
        friendly.symlink_to(snap.relative_to(self.root))
        self.assertEqual(rename_local([str(friendly)], self.name, False), self.dst[1:])
        self.assertEqual(self.dst[1].readlink(), snap.relative_to(self.root))
        self.assertEqual(self.dst[1].read_text(), "weights")
        self.assertFalse(friendly.is_symlink())

    def test_second_link_failure_rolls_back_first(self):
        link = os.link

        def fail_second(old, new, **kwargs):
            if new == self.dst[1]:
                raise OSError("second link failed")
            link(old, new, **kwargs)

        with patch("tinygguf.rename.os.link", fail_second), self.assertRaises(OSError):
            self.rename()
        self.assertTrue(all(p.exists() for p in self.src))
        self.assertFalse(any(p.exists() for p in self.dst))
