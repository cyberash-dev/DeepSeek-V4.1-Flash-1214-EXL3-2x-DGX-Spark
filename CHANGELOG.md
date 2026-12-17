# Changes

## Unreleased · 3.02 bpw on two DGX Sparks

Based on [MiaAI-Lab v1.4.1](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/3f1096ca3ca9349a0058b26f87c24fbee4c54e06).

- Switch to the 1214 stock EXL3 3.02 bpw checkpoint, verified against 48 SHA-256 digests. Fetch only missing files. Synchronize listed paths without deleting unrelated files on the worker.
- Bind the API to loopback on port 18888. Use dedicated container and state names. The profile uses 16 slots, a shared 524,288-token pool, a 262,144-entry Engram cache, immediate SSE delivery and up to 2,048 prefill rows during decode.
- Patches 0088 and 0089 bypass draft generation on batches with at least eight active greedy requests whose common prompt prefix exceeds half of the longest prompt. Other workloads keep DSpark available.
- Patch 0090 lets a single stream widen from three to five candidate tokens if both widths are available and at least eight recent rounds average 2.25 tokens per round or more. The history holds up to 16 rounds.
- Include the measured bit allocation, corrected metadata procedure, offline checks and a 15-request streaming benchmark. Rebuild the image when changing engine patches.
