# EXL3 3.02 bpw conversion record

For inference, use the [main setup instructions](../README.md) and the prepared checkpoint. Rebuilding from the source weights requires separate conversion software and much more disk space. This directory contains the measured bit allocation and release metadata tool. It does not contain the private recovery state from the two conversion passes.

## Bit allocation

[`recipe.yaml`](recipe.yaml) is the exact JSON-compatible YAML input to the second pass. Its SHA-256 is `a3c769c65afc70525f1c587a900122f767dbfeafe435e0c3e4ab281ead7bfb4f`. ExLlamaV3 reads the individual matrix widths from `tensors`. The nominal target of 3 in the file produced an average of **3.02 bpw excluding the output head**.

| Width | Matrices in `tensors` |
| ---: | ---: |
| 3 | 46,080 |
| 4 | 1,255 |
| 5 | 558 |
| 6 | 2 |
| 8 | 4 |

The head has its own `head_bits=6` setting. The 47,899 entries plus the head matched all 47,900 packed matrices in the checkpoint. This includes 1,198 MTP matrices absent from the converter's `tensor_storage` listing. The full weight index contains 192,496 tensors across 39 numbered files and `projections.safetensors`.

## Inputs and tools

- [DeepSeek V4.1 Flash 1214 source weights](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522), revision `1589ebaad349c28fa53ee02584ff0b48c1728522`.
- [ExLlamaV3 conversion fork](https://github.com/anoane/exllamav3-anemone/tree/c341a8f5faf54498c5cbe4bc84d22cbc129fdb75), revision `c341a8f5faf54498c5cbe4bc84d22cbc129fdb75`.
- [easthambuilds conversion materials](https://huggingface.co/easthambuilds/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw/tree/2913ea75b326801b6645bc2ffaefb485d049abc2/provenance), revision `2913ea75b326801b6645bc2ffaefb485d049abc2`. The original allocation records Mia-AiLab's per-matrix widths. This release changes the routed experts on layers 18–22. See [the source license](LICENSE.recipe).

The original conversion used these files from the pinned `provenance/` directory.

| Input | SHA-256 |
| --- | --- |
| `recipe/recipe-dsv41-mia29.yaml` | `22b7843807ac6cfe39c2429bff6da5b8143591cf5f4a4a18ef00172ecad0ffb4` |
| `patches/exllamav3-c341a8f5-dsv41-convert.patch` | `5229d47ee3c847b204879af4d50c6466c53956d666ddd039beb7b5b64af795c9` |
| `patches/exllamav3-c341a8f5-dsv41-remote.patch` | `963a2810c9fe0a464037aad5d714c7522d3bb34b7ec4a2ae93d35f45544708a9` |
| `tools/exl3-image-pins.txt` | `f99a6f284ed41531d5d5c171a72769acba375dac25bf4d869ed74b49db67d6e9` |

## How the checkpoint was built

1. Apply the conversion and remote patches to the pinned fork, in that order. Preserve each layer's original FP32 `ffn.gate.bias` when saving quantized tensors. Use the same software on both GB10 nodes. The run used `NVIDIA_TF32_OVERRIDE=0`, unset `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE`, and set `RQ_CAPTURE=1` and `RQ_VERIFY=1`.
2. Convert the 1214 source using the original allocation and `--bits 2.9`. Use the converter's bundled calibration mix with 128 rows of 2,048 tokens and one remote worker. Keep per-layer tensors for replay. The initial run was interrupted at layer 10. After replaying layers 0–8, the recomputed layer 9 matched its earlier checksum.
3. Run `tools/fix_markov_names.py` on the compiled checkpoint and source directory, then `tools/fix_config_avg_bits.py` on the checkpoint. Preserve the tokenizer and chat template from the pinned 1214 source.
4. Replay the saved tensors for layers 0–17 to recover calibration state. Use this directory's `recipe.yaml` with `--bits 3 --max_module 26` for the second pass. In this converter revision the pass ends after layer 22. Both passes used the following common options.

   ```text
   --head_bits 6 --mtp_bits 4 --vision_bits 16 --ngram_bits 16
   --codebook mul1 --out_scales always --cal_rows 128
   --checkpoint_interval 100000000 --remote_workers <worker-address>:9611
   ```

5. Replace only the routed expert tensors in shards 19, 20 and 21, corresponding to layers 18–19, 20–21 and 22 respectively. This increases 5 layers × 384 experts × 3 projections from 2 to 3 bits. Keep all other tensors unchanged. The index's `metadata.total_size` becomes 219,074,017,976 payload bytes. Set `quantization_config.avg_bits` in `config.json` and `bits` in `quantization_config.json` to 3.02.
6. Refresh the per-matrix metadata as described below. Check that each `.trellis` tensor has the requested width by dividing the last dimension by 16. Verify all 40 FP32 routing biases against the source. The two external Engram shards are prepared separately during installation.

The recovery run used local replay code and an adjusted worker. A clean conversion using the final map in a single pass has not been tested. It can change downstream calibration, so byte-for-byte reproduction is unverified. Use the released weights for the reported benchmarks.

## Preparing the metadata for release

After replacing the three numbered shards, the working checkpoint still described 5,760 packed matrices with their original widths. [`metadata.py`](metadata.py) reads the safetensors headers and updates `bits_per_weight`, `shape` and `n_bytes` in a new JSON file. The source weights stay untouched. The destination directory must already exist and the output file must be new.

```bash
python3 -I -B quantization/metadata.py "$CHECKPOINT" "$STAGING/quantization_config.json"
python3 -B -m unittest discover -s quantization
```

The original checkpoint produced SHA-256 `c2706a624c8cabd3fe381dfcdb50571d88affebd5578a943005c80f4a7c59099` for the staged file. The other 41,248 module records were unchanged.
