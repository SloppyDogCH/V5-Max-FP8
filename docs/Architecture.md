# Execution and fidelity

**Built with Fish Audio** · 0.1.0-alpha.1

The launcher validates the plan and the stored model receipts, then creates one isolated process. The process imports the pinned ComfyUI runtime directly. No HTTP service is required for the CLI. The optional ComfyUI frontend runs in CPU mode and calls the same CUDA worker through a short-lived local plan. It never calls another ComfyUI server.

![Expert staging for the three-line Alpha run. The disk holds 10,240 experts, system RAM caches 1,160 and the GPU caches 823.](figures/memory.svg)

The 1,160 host slots correspond to 29 per layer in the [measured Alpha batch](Benchmark.md). Host capacity changes with available memory.

1. Verify the SHA-256 and length of the pinned original inputs. Convert the official FP8 experts with their FP32 scales, keep the BF16 backbone, fuse projections, select the output rows and fold codec weight norm.
2. Pack 40 layers × 256 experts, each with a 2 MiB gate/up projection and a 1 MiB down projection. Append FP32 scales. Read back both projections and scales for all 10,240 experts. Reuse the cache only when receipts match.
3. Use unpinned expert storage, a bounded host cache and a 2,472 MiB GPU cache target. The host budget decreases as available RAM or commit falls. Stored weights retain their source precision.
4. Prefetch predicted experts. A wrong prediction affects traffic only. The actual routing indices select the experts. The host and GPU coordinate via a pinned mailbox. The Alpha bounds a GPU stage wait to 400 ms and a host route wait to 1,200 ms. An error aborts the batch. Never use a run that lacks total.json.
5. Expand FP8 to BF16 for the expert matrix operations. The vector-only speed path is not exposed by the launcher. Each line has its own prompt and seed. After generation, the codec decodes the codebooks into mono 44.1 kHz float WAVs.

## How to compare

Run the same plan twice under the same hardware and software, then compare two output prefixes. For example, from the project directory in PowerShell use the following command.

~~~powershell
& .\.local\venv\Scripts\python.exe -B -m tools.compare ".local\outputs\FIRST\001" ".local\outputs\SECOND\001"
~~~

The tool reads actual float PCM samples, NumPy codebooks and route bytes. It ignores WAV container timestamps. A nonzero exit means at least one comparison failed. Comparing one configuration does not establish equality across all drivers, inputs or model versions.

## Timing

Each successful batch records total_s from model GPU preparation through WAV output, output_s for the audio duration and rtf as their ratio. process_s also counts initialization, imports and reference encoding inside the worker. It excludes launcher overhead and process shutdown. Per-line steady_ms excludes the first six frame callbacks. The first frame is an internal generation step. Playback is available after decoding.

## Known limits

This is a single Windows x64 GPU build. The MSVC build uses AVX2 and the CUDA driver API. It depends on the exact ComfyUI and PyTorch internals in the lock. The model and pack together take about 72.37 GB, plus the environment and any retained official inputs. The workload is sensitive to other disk, GPU and RAM use. PyTorch can report an uncaptured-free warning during CUDA graph teardown. The warning is left visible. Check exit status and independently validate completed results. Avoid using this Alpha as a background service.
