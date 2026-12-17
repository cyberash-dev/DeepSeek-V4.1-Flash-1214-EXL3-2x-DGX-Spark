import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


def prepare(root: Path) -> subprocess.CompletedProcess[str]:
    scripts = Path(__file__).resolve().parent
    shutil.copytree(scripts, root / "scripts", ignore=shutil.ignore_patterns("local.sh"))
    manifest = root / "model" / "SHA256SUMS"
    manifest.parent.mkdir()
    manifest.write_text(
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  weights\n"
    )
    cli = root / "hf"
    cli.write_text(
        "#!/bin/bash\n"
        "set -eu\n"
        '[[ $1 == download && $2 == cyberash/DeepSeek-V4.1-Flash-1214-EXL3-3.02bpw ]]\n'
        '[[ $3 == weights && $4 == --local-dir ]]\n'
        'printf abc > "$5/weights"\n'
    )
    cli.chmod(0o700)

    return subprocess.run(
        ["bash", "scripts/prepare.sh", "--weights-only"],
        cwd=root,
        env={
            "HOME": str(root),
            "PATH": f'{root}:{os.environ["PATH"]}',
            "MODEL_DIR": str(root / "checkpoint"),
            "IMAGE": "local:test",
        },
        capture_output=True,
        text=True,
        timeout=10,
    )


class CheckpointTests(unittest.TestCase):
    def test_downloads_missing_weights_without_starting_docker(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            run = prepare(root)

            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual((root / "checkpoint/weights").read_bytes(), b"abc")

    def test_refuses_corrupt_existing_weights_without_replacing_them(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "checkpoint/weights"
            weights.parent.mkdir()
            weights.write_bytes(b"abd")

            run = prepare(root)

            self.assertNotEqual(run.returncode, 0)
            self.assertIn("weights: FAILED", run.stdout)
            self.assertEqual(weights.read_bytes(), b"abd")
