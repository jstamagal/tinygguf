"""Exercise the regression driver offline with stand-in command line tools."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "regress.sh"


def executable(path, script):
    path.write_text("#!/bin/sh\n" + script)
    path.chmod(0o755)


class RegressionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        executable(self.root / "tinygguf", 'test "$1" != bad-build && echo "$1" > "$3"')
        executable(self.root / "llama-completion", r"""
            case "$(cat "$2")" in
                crash) echo partial; echo 'engine failed' >&2; exit 1 ;;
                empty) echo ;;
                prompt) echo 'The quick brown fox' ;;
                eos) echo ' [end of text]' ;;
                varying) echo "$$" ;;
                *) printf 'binary\000output\377' ;;
            esac
        """)

    def run_suite(self, specs, reference=""):
        src = self.root / "specs"
        src.write_text(specs)
        return subprocess.run(
            ["bash", SCRIPT, self.root / "results"], capture_output=True, text=True, timeout=10,
            env=dict(os.environ, PATH=f"{self.root}:{os.environ['PATH']}", REGRESS_LIST=str(src),
                     TINYGGUF_LLAMA_BIN=str(self.root), TINYGGUF_REFERENCE_BIN=str(reference)),
        )

    def test_bad_jobs_fail_the_whole_suite(self):
        p = self.run_suite("bad-build\ncrash\nempty\nprompt\neos\nvarying\ngood\n")
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(p.stdout.count("FAIL"), 6, p)
        self.assertEqual(p.stdout.count("OK"), 1, p)
        logs = (self.root / "results").glob("*.log")
        self.assertIn("engine failed", "".join(log.read_text() for log in logs))

    def test_empty_list_fails(self):
        self.assertNotEqual(self.run_suite("# no fixtures\n\n").returncode, 0)

    def test_reference(self):
        ref = self.root / "reference"
        ref.mkdir()
        binary = ref / "llama-completion"
        executable(binary, r"""case "$*" in
            *"-ngl 0"*) printf 'binary\000output\377' ;;
            *) exit 2 ;;
        esac""")
        p = self.run_suite("good", ref)
        self.assertEqual(p.returncode, 0, p)
        executable(binary, r"printf 'binary\000different'")
        p = self.run_suite("good", ref)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("reference mismatch", p.stdout)
