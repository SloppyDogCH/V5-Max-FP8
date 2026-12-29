# Sources and reuse review

**Built with Fish Audio** · 0.1.0-alpha.1 · 2026-12-29
This is an independent community project. The licenses below apply to their respective components.

| Files or resource | Origin and changes | License treatment |
| --- | --- | --- |
| v5max/engine.py, pipeline.py, tier.py, dense.py, streams.py, router.py, single_instance.py, *.cu and native/*.cpp | V5 local accelerator and routing experiments. The Alpha uses package-relative imports, private storage, exactbatch only, a separate lock and a bounded host/GPU wait. | GPL-3.0-only for project-owned portions. |
| v5max/pack_experts.py, v5max/worker.py, profile.json, tools/streaming_safetensors.py | V5 cache writer, standalone batch driver, fidelity profile and local conversion utilities. Input and output paths and reference handling changed. | GPL-3.0-only for project-owned portions. |
| CLI, tests, comparison tool, installer, ComfyUI adapter and examples | Alpha integration, validation and build scripts. | GPL-3.0-only for project-owned portions. |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI/tree/cab5f4e13b83c58482cd514afb22ca925e117638) | Separately fetched Windows runtime, commit cab5f4e1. No edits to an existing installation. | GPL v3 and applicable third-party notices in upstream. |
| [ComfyUI-Drama3](https://github.com/PedroMarinhoDev/ComfyUI-Drama3/tree/cb44d7cbbe80f51611153579df58da69ee9dc01f) | Pinned runtime, commit cb44d7cb. The installer edits loader.py and tools/convert.py in its private copy for lower memory use. | Upstream GPL v3 with Fish Audio and Apache 2.0 exceptions. See [the upstream notice](../licenses/ComfyUI-Drama3-NOTICE.txt). |
| [Official model and codec](https://huggingface.co/fishaudio/drama-3) | Revision 78e5ab79e49aa9a25abe8799eff2c4d73a1c3216. Obtain from source. The pack contains model data. | [Fish Audio Community License 1.0](../licenses/FISH-AUDIO.txt), including use, distribution, attribution and hosted-service terms. |
| PyTorch, third-party Python packages, MSVC, CUDA drivers and toolkit | Separately installed. The source ZIP contains no runtime binaries. | Their respective terms apply. |

## Distribution scope

The [GNU General Public License version 3](../LICENSE) covers the original V5 Max accelerator and integration code in this repository. The project distributes source code only. The installer separately retrieves pinned upstream code and, when requested, model files. Third-party notices are retained under [licenses](../licenses). The project license does not relicense those materials.

The installer locally modifies the ComfyUI-Drama3 loader and conversion tools as detailed in [NOTICE](../NOTICE). Review the upstream obligations before redistributing a modified runtime, a binary bundle, or any model files. Anyone providing speech generation to third parties should review the Fish Audio Community License, including sections III and IV. Use voices only when you have the appropriate rights.
