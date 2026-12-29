# V5 Max · FP8 inference for Fish Audio Drama 3

**Built with Fish Audio** · 0.1.0-alpha.1 · Public alpha · [GPL-3.0-only](LICENSE)  
[繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md) · [Architecture](docs/Architecture.md) · [Measurements](docs/Benchmark.md)

Run the original FP8 expert weights, FP32 block scales and BF16 backbone with a GPU cache, a bounded RAM cache and NVMe reads. This independent project targets offline Windows inference. Only the single-GPU exactbatch path is exposed.

## Quick start

[Download the source ZIP](https://github.com/SmraCheung/V5-Max-FP8/archive/refs/heads/main.zip), extract it and open PowerShell in the folder containing Install.cmd. Read the requirements and model terms below before downloading the weights.

| Interface | Start | Output |
| --- | --- | --- |
| Command line | Run.cmd with a JSON plan | 44.1 kHz mono float WAV, one file per line |
| Local ComfyUI | Start-ComfyUI.cmd and [the example graph](examples/ComfyUI.json) | Audio preview plus the same raw WAV |

On the tested RTX 3080, a three-line batch generated 15.60 seconds of speech in 50.09 seconds after initialization. The raw samples, codec IDs and routing sequences matched the previous V5 fidelity build in all three cases. [See the measurements and limits](docs/Benchmark.md).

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
