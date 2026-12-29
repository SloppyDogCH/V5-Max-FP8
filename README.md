# V5 Max · FP8 inference for Fish Audio Drama 3

**Built with Fish Audio** · 0.1.0-alpha.1 · [GPL-3.0-only](LICENSE) · [繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md)

Run Drama 3’s 35B model offline on Windows with the original FP8 experts and BF16 backbone. The CLI and ComfyUI node use the same single-GPU `exactbatch` engine.

[![Three-line RTX 3080 test. Local FP8 took 401.59 s line by line, Alpha took 50.09 s in one batch. The observed speedup was 8.02×.](docs/figures/speed.svg)](docs/Benchmark.md)

**The Alpha batch saved about 5 minutes 51 seconds on 15.60 seconds of speech.** On one RTX 3080, the local line-by-line workflow took 401.59 s and the public Alpha batch took 50.09 s. The runs used the same weights, synthetic reference, three lines and seeds. Available RAM and cache sizes differed. Both times exclude startup and reference encoding.

[Download source](https://github.com/SloppyDogCH/V5-Max-FP8/archive/refs/heads/main.zip) · [Install](#install-from-source) · [Benchmark and limits](docs/Benchmark.md) · [Measured values](docs/benchmark-data.json)

## Did the audio change?

All **688,128 float32 samples** and **3,360 codec IDs** matched across the two Mandarin lines and one Japanese line. The orange trace is the sample-by-sample difference. Its maximum absolute value was zero.

![Three aligned pairs of measured waveforms. The difference stays at zero throughout all three lines.](docs/figures/pcm.svg)

## How a 38.58 GB model runs on a 10 GB GPU

The model selects eight experts per layer. V5 Max prefetches likely choices from NVMe into a bounded RAM cache and stages the selected weights on the GPU. In this run the GPU cache held **823 of 10,240 experts** at a time. All experts remained available, with no additional quantization.

![The SSD contains all 10,240 experts. This batch used 1,160 host cache slots and 823 GPU cache slots.](docs/figures/memory.svg)

The 8.04% figure describes expert cache capacity. The backbone, codec and other buffers also use VRAM. [See how inference works](docs/Architecture.md).

## Quick start

[Download the source ZIP](https://github.com/SloppyDogCH/V5-Max-FP8/archive/refs/heads/main.zip), extract it and open PowerShell in the folder containing Install.cmd. Read the requirements and model terms below before downloading the weights.

| Interface | Start | Output |
| --- | --- | --- |
| Command line | Run.cmd with a JSON plan | 44.1 kHz mono float WAV, one file per line |
| Local ComfyUI | Start-ComfyUI.cmd and [the example graph](examples/ComfyUI.json) | Audio preview plus the same raw WAV |

## Tested setup

Windows x64, RTX 3080 10 GB, 32 GB system RAM, i7-12700F, NVMe SSD. Install the NVIDIA driver, CUDA Toolkit with CUDA_PATH (tested with 13.2), Visual Studio 2022 x64 C++ tools with the Windows SDK, and uv. The installer creates an isolated Python 3.13 environment. Choose a short writable path on local NTFS. Budget around 125 GB free for the full download and build, or 85 GB in addition to an existing original source folder. Leave the GPU free while generating.

## Install from source

Read [NOTICE](NOTICE), [the model terms](licenses/FISH-AUDIO.txt) and [the source review](docs/Provenance.md) first. The installer downloads pinned code and dependencies. It never searches for a host ComfyUI or reconfigures one. From the extracted project directory in PowerShell choose one command.

~~~powershell
# Use official original shards, not a converted single file
.\Install.cmd --source "E:\Models\drama-3"

# Or fetch the pinned model from the official repository
.\Install.cmd --download
~~~

The [manifest](tools/model.json) identifies the 15 original shards, index, configuration, license and codec. Installation verifies the original inputs, converts on CPU, builds both native DLLs and checks all packed projections and scales. Allow several minutes. Keep the resulting .local directory private. Never package the whole working tree.

## Generate

~~~powershell
.\Run.cmd doctor
.\Run.cmd validate .\examples\tts.json
.\Run.cmd run .\examples\tts.json
~~~

Double-click Run.cmd for the included Mandarin and Japanese example, or drop a UTF-8 JSON plan on it. Each line has independent text and seed. The language field is a label. With no reference the model invents a voice, which may change between lines. Use [voice.json](examples/voice.json) for a single shared reference. Supply your own authorized mono or stereo recording and its exact transcript. A relative path resolves from the plan. The reader accepts up to 90 seconds, with no automatic 20-second cut. Actual long-reference capacity is hardware-dependent. Use only voices you have permission to use.

Results are in .local/outputs under a new timestamp. Play the numbered WAVs. total.json appears only on complete success. The line files contain the script, timing, seed, raw codebooks and route bytes. Treat these as private. No repair, mastering or automatic publishing is applied.

## Optional ComfyUI

Run Start-ComfyUI.cmd and open [the local UI](http://127.0.0.1:18295). Drag [ComfyUI.json](examples/ComfyUI.json) into it. The upper text box is the line to speak. The lower one is the optional reference transcript. For cloning, connect a Load Audio node to reference and supply that transcript. The CPU frontend calls the same isolated GPU worker. PreviewAudio plays a converted preview. Keep the original float WAV for comparison. Stop the frontend with Ctrl+C in its window. The port must be free.

## Checks and maintenance

~~~powershell
.\.local\venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\Run.cmd verify
~~~

Doctor checks file receipts, the CPU instruction set and DLL entry points. Verify rereads the large files. If interrupted, inspect any .part or .building files under .local before moving the unfinished file aside and retrying. A mismatch is a stop condition. Do not rename a different model or disable its digest check. When the GPU is busy, wait and retry. The launcher does not unload other services. There is no automatic fallback to another precision or to a cloud service.

This build has no real-time or streaming guarantee. Model files, upstream archives, recordings and precompiled binaries are excluded from this release. See [known limits](docs/Architecture.md) and [attribution](NOTICE).

## License

The original accelerator and integration code is licensed under [GNU GPL v3 only](LICENSE). Third-party materials retain their own licenses. The model and codec are acquired separately under the [Fish Audio Community License 1.0](licenses/FISH-AUDIO.txt). Review the terms for your use, including the restrictions on voice imitation, commercial uses, hosted services and redistribution. This independent community project is not endorsed by Fish Audio. See [license scope and sources](docs/Provenance.md).
