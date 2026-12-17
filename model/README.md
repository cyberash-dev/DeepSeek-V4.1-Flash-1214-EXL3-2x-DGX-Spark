---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
  - exl3
  - tensorfold
  - dgx-spark
  - quantized
---

# DeepSeek V4.1 Flash 1214 · EXL3 3.02 bpw

A community quantization of the [original 1214 checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) for **two NVIDIA DGX Spark systems**. The model uses the original chat template and tokenizer. No fine-tuning or behavioral edits were applied.

[Installation and benchmarks](https://github.com/cyberash-dev/DeepSeek-V4.1-Flash-1214-EXL3-2x-DGX-Spark) · [Layer allocation](https://github.com/cyberash-dev/DeepSeek-V4.1-Flash-1214-EXL3-2x-DGX-Spark/tree/main/quantization) · [SHA-256](./SHA256SUMS)

## What to download

The 40 safetensors files total 219,093,697,496 bytes (204.05 GiB). They include 39 numbered shards and `projections.safetensors`. Keep the index, tokenizer, template, encoding module and configuration files with the weights. Use the paired TensorFold recipe to download, verify, synchronize and load them.

The two external Engram tables are separate. The setup script fetches shards 47 and 48 from the pinned DeepSeek source, approximately 203 GB combined, then packs each rank's tables. Allow space for the downloaded tables, packed files, engine image, assets and runtime caches.

## Format and evaluation

- EXL3 `mul1`, 3.02 bits per weight excluding the output head. The head uses 6 bits. Routed expert projections in layers 18–22 use 3 bits.
- Compared with the original checkpoint on 1,196 positions, the 3.02 bpw variant reached 95.23% top-1 agreement and 0.01686 nats mean KL divergence. The initial 2.9 bpw conversion reached 93.48% and 0.02223 nats on the same sample.
- On a small 60-question [ruMMLU](https://huggingface.co/datasets/MERA-evaluation/MERA/tree/15c0e5b8e27551b50aa27f5497074810c8740661/data/rummlu) subset, the original scored 47 correct and this conversion scored 46. These are limited checks before inference-time expert pruning.
- The reference server uses `EXPERT_TOPP=0.85`, which can change outputs. It also uses one shared KV pool of 524,288 tokens. The longest retrieval test used 251,115 prompt tokens.
- The release metadata reflects the packed shapes of 5,760 upgraded matrices. The weights are byte-identical to those used for the measurements.

## License and attribution

The [DeepSeek MIT license](./LICENSE) applies to the model. Thanks to DeepSeek, MiaAI-Lab, the TensorFold and ExLlamaV3 contributors, and the authors of the [conversion materials](https://huggingface.co/easthambuilds/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw/tree/2913ea75b326801b6645bc2ffaefb485d049abc2/provenance). See the [conversion record](https://github.com/cyberash-dev/DeepSeek-V4.1-Flash-1214-EXL3-2x-DGX-Spark/blob/main/quantization/README.md) for revisions and limitations.
