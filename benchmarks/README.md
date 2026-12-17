# Measuring generation speed

These are measurements on two 128 GB NVIDIA DGX Sparks in tensor parallel mode with two RoCE links. The stock 3.02 bpw profile used TensorFold `83b5b7f`, the [90 patches](../zig/patches-upstream), `EXPERT_TOPP=0.85`, 16 slots, a 524,288-token shared KV pool and immediate SSE delivery. Reproduce on the first node after the server is warm and idle. The benchmark clients use Python's standard library. Leave the default API on loopback.

## Sequential generation

```bash
mkdir -p runs
python3 -B benchmarks/long_decode.py > runs/long.json
```

The [client](long_decode.py) runs five prompts with seeds 1400, 1401 and 1402, at temperature 0.7, top-p 0.95 and a 1,024-token limit. Only the reasoning prompt enables thinking. Per request, speed is the number of completion tokens after the first divided by the interval from first to last nonempty streaming delta. The overall rate divides total tokens after the first in each response by total decode time. It excludes prompt processing. Each task row is a median of three requests.

| Task | After deployment, Dec 17 | Public benchmark client, Dec 18 |
|---|---:|---:|
| Russian essay | 64.85 | 65.63 |
| Python library | 115.47 | 115.28 |
| Reasoning | 76.49 | 76.20 |
| Russian database explanation | 84.84 | 85.36 |
| Rust implementation | 96.12 | 95.67 |
| **Combined sequential rate, tok/s** | **84.12** | **84.54** |

Before deployment, two runs of 15 requests each yielded 82.6 tok/s on the previous build and 84.7 tok/s with adaptive width. Seeds were reused. Token hashes matched across builds on 13 of 15 inputs. The same sampling parameters do not guarantee identical continuations. This is a performance test. See the [model card](../model/README.md) for the separate conversion quality checks.

## Concurrent generation

```bash
python3 -IB tools/bench.py --url http://127.0.0.1:18888 \
  --suite multi --streams 10,12,16 --reps 3 --decode-tokens 256 \
  --salt morestreams --out runs/concurrent.json --label stock
python3 -B benchmarks/mixed.py > runs/mixed.json
```

The first test uses similar prompts and zero temperature. The second interleaves Russian prose and English-language Python requests at temperature 0.7. For each group, divide the total completion tokens minus one per client by elapsed time from the earliest first token to the latest final token. The reported value is a median of three runs. The original mixed measurement followed smaller batches of 6–12 clients. Running only 16 changes the warm-up.

| Clients | Similar prompts, combined tok/s | Mixed prompts, combined tok/s |
|---:|---:|---:|
| 8 | 158.0 | 162.7 |
| 10 | 171.1 | 178.7 |
| 12 | 185.4 | 175.7 |
| 16 | 222.0 | 191.4 |

On Dec 18 the standalone `mixed.py` client measured 189.5, 193.3 and 190.4 tok/s, for a median of **190.4 tok/s**. This repeat ran directly at 16 clients.

The three 16-client greedy runs yielded 222.0, 211.4 and 223.2 tok/s. Median time to first token over all 48 requests increased from 1.78 s on the previous build to 3.45 s. The previous build measured 217.8 tok/s on similar prompts and 193.0 tok/s on mixed prompts. A repeated comparison in reverse order put the previous build slightly ahead on both. The change favors long, single-stream requests. No consistent throughput improvement was observed at 16 clients.

## Long context, streaming and tool calls

```bash
python3 -IB tools/bench.py --url http://127.0.0.1:18888 \
  --suite needle --needle-sizes 32768,131072,262144 --depths 0.6 \
  --salt ds-fast --timeout 650 --out runs/needle.json --label stock
python3 -IB tools/smoothness.py --suite interrupted_c2,interrupted_c3 --salt ds7a --json runs/gaps.json
python3 -B tools/toolcheck.py
python3 -IB tools/prompt_reuse.py 40000 --require-counter
```

The model retrieved the test phrase at 60% depth in all three cold prompts (31,439, 125,571 and 251,115 actual tokens). Times to first token were 10.51, 45.32 and 101.71 s. Repeated prompts may hit the cache, so change the salt for a cold run. A subsequent image transcription took 14.63 s with a cold encoder and 1.84 s on repeat.

With two ongoing chats and four arriving documents, the median longest output gap across seeds `ds7a`, `ds7b`, `ds7c` dropped from 9.98 s to 0.99 s. The large document's first token took 12.32 s instead of 6.04 s and total time increased from 20.21 s to 21.83 s. Set `PREFILL_DECODE_ROWS=512` for a shorter gap at the cost of longer overall time.
