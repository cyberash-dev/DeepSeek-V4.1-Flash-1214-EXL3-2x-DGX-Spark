# DeepSeek V4.1 Flash 1214 on two DGX Sparks

[Русский](README.ru.md) · [3.02 bpw weights](https://huggingface.co/cyberash/DeepSeek-V4.1-Flash-1214-EXL3-3.02bpw) · [Measurements](benchmarks/README.md) · [Quantization](quantization/README.md)

Run the stock 1214 model across two NVIDIA GB10 GPUs using TensorFold, EXL3 `mul1` and RoCE. The first Spark serves an OpenAI-compatible endpoint on loopback. The second runs the other tensor-parallel rank. The recipe supports images, tool calls, streaming and prefix reuse.

This independent build derives from [MiaAI-Lab v1.4.1](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/3f1096ca3ca9349a0058b26f87c24fbee4c54e06). It uses a higher bit allocation for routed experts in layers 18–22, a 16-slot profile and three additional [draft scheduling patches](CHANGELOG.md).

| Workload on our pair | Measured generation rate |
|---|---:|
| One Russian essay, 1,024 output tokens | 64.9 tok/s |
| One Python task, 1,024 output tokens | 115.5 tok/s |
| 16 varied prose and Python requests, combined | 191.4 tok/s |
| 16 similar greedy prompts, combined | 222.0 tok/s |

The two 16-request rows measure throughput across the group. For the last row, median time to first token was 3.45 s. Results vary with prompts, cache state and sampling. See the [benchmark procedure and trade-offs](benchmarks/README.md).

## Before you start

- Two 128 GB DGX Sparks running Linux with the NVIDIA driver, GPU-enabled Docker, working RDMA interfaces and a direct ConnectX link. The tested pair used two RoCE rails. Both GPUs need to be free for the first start.
- Bash 5, Git, Python 3.12, OpenSSH, rsync, GNU coreutils, util-linux, iproute2 and curl. Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) on the first Spark. Add `hf` to the shell's PATH. The tested CLI was 1.32.0.
- The first user needs noninteractive SSH to the worker, Docker access on both nodes and access to the base image `nvcr.io/nvidia/pytorch:26.07-py3`. Verify host keys before unattended use. The build downloads pinned sources from GitHub and Hugging Face.
- Plan for about **204 GiB of model files per node**, approximately 95 GiB for each packed Engram set and 103 GiB per prepared cache. The head may also hold about 189 GiB of raw Engram data and a temporary worker pack. Allow extra space for Docker, generated assets and sessions.

## Quick start

Run these commands on the first Spark.

```bash
git clone https://github.com/cyberash-dev/DeepSeek-V4.1-Flash-1214-EXL3-2x-DGX-Spark.git
cd DeepSeek-V4.1-Flash-1214-EXL3-2x-DGX-Spark
cp scripts/local.sh.example scripts/local.sh
${EDITOR:-vi} scripts/local.sh
```

Replace the example `WORKER` with the SSH destination of the second Spark. For fast synchronization, use the worker's direct-link address. If SSH uses another interface, set `FABRIC_PEER` to the worker's ConnectX IP. Set `WORKER_MODEL_DIR` to an absolute path if the accounts have different home directories. Use dedicated paths without spaces. Keep `scripts/local.sh` private.

```bash
DRY_RUN=1 ./start.sh
./start.sh
```

The dry run contacts the worker and shows the launch plan without starting containers. The first real start builds the engine, copies it to the worker, downloads missing checkpoint files with up to eight workers, and verifies [SHA-256](model/SHA256SUMS) on both nodes. It fetches and packs the two external Engram shards from the pinned [DeepSeek source](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522), generates GPU assets and tests a completion. Subsequent starts reuse the preparation state.

To check just the local checkpoint, use `./scripts/prepare.sh --weights-only`. For existing files, set `MODEL_DIR` to the exact 3.02 bpw release. A checksum error stops preparation. Move only the failed files aside before retrying. To repeat full preparation while the server is stopped, run `./scripts/prepare.sh`.

## Connect

Use `http://127.0.0.1:18888/v1` and model ID `DeepSeek-V4.1-Flash-1214`. For a remote client, run `ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:18888:127.0.0.1:18888 user@head` on the client. The default API has no authentication. Keep it on loopback.

```bash
curl -fsS http://127.0.0.1:18888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1214","messages":[{"role":"user","content":"What is 17 times 23?"}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```

## Operation

| Command or setting | Purpose |
|---|---|
| `./stop.sh` | Stop the pair. Active requests are interrupted. |
| `./start.sh restart` | Apply configuration changes. |
| `CONTEXT=524288`, `POOL_TOKENS=524288` | One shared KV pool across up to 16 active requests. |
| `EXPERT_TOPP=0.85` | Faster, approximate expert selection. After stopping, use `EXPERT_TOPP='' ./start.sh` to disable pruning. |
| `PREFILL_DECODE_ROWS=2048` | Favor throughput when new prompts arrive during generation. Set 512 for shorter interruptions. |
| `API_KEY=1` | Generate a local API key. See `API_KEY_FILE` in [config.sh](scripts/config.sh). |

The longest tested retrieval prompt contained 251,115 tokens. A larger 1M-token configuration hit the memory guard with vision. Keep the guards enabled. A single 524,288-token prompt has not been tested.

## Provenance

The build uses [TensorFold 83b5b7f](https://github.com/ashhart/TensorFold/tree/83b5b7f186570f74066f31454b43f499d54a8628) with [90 patches](zig/patches-upstream). The measured engine fingerprint is `95fb8a96739f`. The [model card](model/README.md) describes the weights and a small quality check. See [credits](CREDITS.md), [license](LICENSE) and [notices](NOTICE).
