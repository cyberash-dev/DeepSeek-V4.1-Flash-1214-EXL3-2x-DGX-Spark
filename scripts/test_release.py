import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


def profile(expression: str) -> str:
    root = Path(__file__).resolve().parents[1]
    command = f"source scripts/config.sh\n{expression}"

    return subprocess.check_output(
        ["bash", "-eu", "-c", command],
        cwd=root,
        env={"HOME": "/nonexistent", "PATH": os.environ["PATH"]},
        text=True,
    ).strip()


class ReleaseTests(unittest.TestCase):
    def test_image_contains_the_benchmarked_engine(self) -> None:
        fingerprint = profile("image_hash")

        self.assertEqual(fingerprint, "95fb8a96739f")

    def test_server_runs_the_published_profile(self) -> None:
        defaults = profile(
            'echo "$MODEL_REPO $HOST $PORT $PARALLEL $CONTEXT $POOL_TOKENS '
            '${DRAFT_PLAIN_STREAMS:-off} $ENGRAM_CACHE $PREFILL_DECODE_ROWS $SSE_PACE"'
        )

        self.assertEqual(
            defaults,
            "cyberash/DeepSeek-V4.1-Flash-1214-EXL3-3.02bpw "
            "127.0.0.1 18888 16 524288 524288 8 262144 2048 0",
        )

    def test_changed_checkpoint_manifest_invalidates_preparation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts = Path(__file__).resolve().parent
            shutil.copytree(scripts, root / "scripts", ignore=shutil.ignore_patterns("local.sh"))
            (root / "config.json").write_text("{}")
            (root / "model.safetensors.index.json").write_text("{}")
            (root / "model").mkdir()
            manifest = root / "model/SHA256SUMS"
            manifest.write_text("first\n")
            command = ["bash", "-eu", "-c", "source scripts/config.sh; model_fingerprint"]
            env = {"HOME": directory, "MODEL_DIR": directory, "IMAGE": "local:test", "PATH": os.environ["PATH"]}
            before = subprocess.check_output(command, cwd=root, env=env)

            manifest.write_text("second\n")
            after = subprocess.check_output(command, cwd=root, env=env)

            self.assertNotEqual(before, after)
