# Credits

This independent release by [cyberash-dev](https://github.com/cyberash-dev) is derived from [MiaAI-Lab's 1214 two-Spark recipe, v1.4.1](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/3f1096ca3ca9349a0058b26f87c24fbee4c54e06). That project provided the deployment scripts, tests and clients, the Docker build, vision service and patches through 0087. Its [original credits](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/3f1096ca3ca9349a0058b26f87c24fbee4c54e06/CREDITS.md) and the [notices](NOTICE) identify the contributors.

| Component | Origin |
|---|---|
| Inference engine, CUDA kernels, TP2 | [TensorFold by Ash Hart and contributors](https://github.com/ashhart/TensorFold/tree/83b5b7f186570f74066f31454b43f499d54a8628) |
| Model, tokenizer, external Engram tables, reference image processing | [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) · [MIT license](model/LICENSE) |
| EXL3 format and conversion | [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [anemone fork](https://github.com/anoane/exllamav3-anemone), Mia-AiLab allocation and easthambuilds [conversion materials](quantization/README.md) |
| Reference asset generation | [jayleaton/deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark) |
| Scheduling experiments | [DeepInfer deployment notes](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md#L299-L316) inspired workload-dependent verification. Execution uses TensorFold on GB10. |

The release adds the stock 3.02 bpw profile, a manifest-based download and verification step, per-installation paths, patches 0088–0090, a long-decode benchmark and the conversion record. See [changes](CHANGELOG.md) for the details. The code and documentation are distributed under [Apache-2.0](LICENSE). The model, upstream reference modules, conversion inputs and container components retain their respective licenses.
