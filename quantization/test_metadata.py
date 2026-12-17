import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from metadata import write_config


def write_checkpoint(directory: Path, columns: int = 48) -> None:
    module = "layers.18.ffn.experts.0.w1"
    key = f"{module}.trellis"
    tensor = {"shape": [1, 2, 32], "n_bytes": 128, "dtype": "torch.int16"}
    record = {"bits_per_weight": 2, "stored_tensors": {key: tensor}}
    config = {"tensor_storage": {module: record}, "bits": 3.02}
    (directory / "quantization_config.json").write_text(json.dumps(config))
    header = {key: {"dtype": "I16", "shape": [1, 2, columns], "data_offsets": [0, 192]}}
    encoded = json.dumps(header).encode()
    (directory / "shard.safetensors").write_bytes(
        len(encoded).to_bytes(8, "little") + encoded + bytes(192)
    )


class MetadataTest(TestCase):
    def test_release_describes_the_requantized_matrix(self) -> None:
        with TemporaryDirectory() as directory:
            source = Path(directory)
            write_checkpoint(source)
            output = source / "release.json"

            write_config(source, output)

            config = json.loads(output.read_bytes())
            matrix = config["tensor_storage"]["layers.18.ffn.experts.0.w1"]
            tensor = matrix["stored_tensors"]["layers.18.ffn.experts.0.w1.trellis"]
            self.assertEqual(matrix["bits_per_weight"], 3)
            self.assertEqual(tensor["shape"], [1, 2, 48])
            self.assertEqual(tensor["n_bytes"], 192)

    def test_existing_destination_is_protected(self) -> None:
        with TemporaryDirectory() as directory:
            source = Path(directory)
            write_checkpoint(source)
            output = source / "quantization_config.json"

            with self.assertRaisesRegex(FileExistsError, "quantization_config.json"):
                write_config(source, output)

    def test_missing_physical_matrix_prevents_publication(self) -> None:
        with TemporaryDirectory() as directory:
            source = Path(directory)
            write_checkpoint(source)
            (source / "shard.safetensors").unlink()
            output = source / "release.json"

            with self.assertRaisesRegex(ValueError, "Missing trellis.*layers.18"):
                write_config(source, output)
            self.assertFalse(output.exists())

    def test_invalid_trellis_is_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            source = Path(directory)
            write_checkpoint(source, columns=47)

            with self.assertRaisesRegex(ValueError, "Invalid trellis.*layers.18"):
                write_config(source, source / "release.json")

    def test_cli_stages_metadata_without_modifying_source(self) -> None:
        with TemporaryDirectory() as directory:
            source = Path(directory)
            write_checkpoint(source)
            config = source / "quantization_config.json"
            original = config.read_bytes()
            output = source / "release.json"
            script = Path(__file__).with_name("metadata.py")

            subprocess.run([sys.executable, "-I", "-B", script, source, output], check=True)

            self.assertTrue(output.is_file())
            self.assertEqual(original, config.read_bytes())
