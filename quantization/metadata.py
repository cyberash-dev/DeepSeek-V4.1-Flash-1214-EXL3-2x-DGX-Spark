import argparse
import json
from math import prod
from pathlib import Path


def write_config(checkpoint: Path, destination: Path) -> None:
    config = json.loads((checkpoint / "quantization_config.json").read_bytes())
    storage = config["tensor_storage"]
    missing = {module for module, record in storage.items() if "bits_per_weight" in record}
    for shard in checkpoint.glob("*.safetensors"):
        with shard.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(size))
        for name, tensor in header.items():
            module = name.removesuffix(".trellis")
            if module == name or module not in storage:
                continue
            record = storage[module]
            missing.remove(module)
            descriptor = record["stored_tensors"][name]
            shape = tensor["shape"]
            start, end = tensor["data_offsets"]
            if (
                tensor["dtype"] != "I16" or not shape or min(shape) < 1
                or shape[-1] % 16 or prod(shape) * 2 != end - start
            ):
                raise ValueError(f"Invalid trellis for {module}")
            record["bits_per_weight"] = shape[-1] // 16
            descriptor["shape"] = shape
            descriptor["n_bytes"] = end - start
    if missing:
        raise ValueError(f"Missing trellis for {min(missing)}")
    with destination.open("x", encoding="utf-8") as output:
        json.dump(config, output, indent=4, ensure_ascii=False)
        output.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage EXL3 metadata from the 3.02 bpw checkpoint headers.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    arguments = parser.parse_args()
    write_config(arguments.checkpoint, arguments.destination)
