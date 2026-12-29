# Alpha verification · 2026-12-29

**Built with Fish Audio** · Windows x64, i7-12700F, RTX 3080 10 GB, 32 GB RAM, NVMe. Python 3.13.15, PyTorch 2.12.1+cu130, CUDA Toolkit 13.2, driver 610.88. ComfyUI 0.46.3. Offline single GPU, exactbatch, FP8 experts with FP32 scales, BF16 backbone, 823 GPU cache slots.

## Weight checks

The official inputs were checked against tools/model.json. Repacking and reading back 40,960 sections covered 10,240 experts, two projections each and their block scales.

| Asset | Bytes | SHA-256 |
| --- | ---: | --- |
| Model | 38,582,507,776 | 444b5ebd16b797bc3170e29bf5d9f46060cbc704f9f620da7ee479c83390359c |
| Codec | 1,565,647,484 | 90e21f45f8a12e0234c2453b7ad0ff78945e73fad68b26cc5cd1a796e526c6ec |
| Expert pack | 32,220,119,040 | 9ee03bccad57fa0f3d2b837dc1e1d74f94e82d137e13c3c4004308aeb44dfc11 |

## Three reference-conditioned lines

One serial batch, the same synthetic reference and transcript as the previous V5 laboratory exactbatch run, seeds as listed, temperature 1.0, top-p 0.9, top-k 0. The comparison read both WAV streams as float32, loaded the NumPy arrays and compared the complete route byte sequences. The reference recording is excluded. These are local regression results. Reproduce your own paired test with an authorized reference and tools.compare.

| Line | Seed | Seconds | Samples | Codec frames | PCM / codes / routes |
| --- | ---: | ---: | ---: | ---: | --- |
| Mandarin A | 12345 | 3.390 | 149,504 | 73 | equal / equal / equal |
| Japanese | 42701 | 4.412 | 194,560 | 95 | equal / equal / equal |
| Mandarin B | 32198 | 7.802 | 344,064 | 168 | equal / equal / equal |

15.604 seconds of audio took 50.086 seconds from GPU model preparation through WAV output (RTF 3.21) and 61.373 seconds within the worker including initialization and reference processing. This run used 29 RAM slots per layer. Performance varies with RAM commit and NVMe load. This comparison uses the local V5 fidelity baseline. It establishes no general equivalence to every upstream implementation.

## Additional checks and limitations

- The two-line no-reference plan produced Mandarin and Japanese. The ComfyUI adapter produced the same PCM, codes and routes as CLI for the first line. Compare the raw WAV, since the UI preview goes through a separate FLAC conversion.
- An early reference run stopped with route wait error -50. The Alpha corrected an unreachable thread-yield branch and extended the per-stage GPU wait from 80 to 400 ms. The complete three-line run above then succeeded. A timeout aborts the run. A CUDA graph teardown warning can still occur.
- Only one system and short lines were tested. The long-reference validator was tested with a synthetic 66-second input. Full synthesis at this length, multi-character performance, other GPUs, and streaming have not been certified.
- Offline model conversion used an existing set of official source shards. The download option uses the same pinned manifest. A complete network transfer of the model has not been tested in this Alpha.
