# V5 Max 保真版

**Built with Fish Audio** · 0.1.0-alpha.1 · [GPL-3.0-only](LICENSE) · [English](README.md) · [繁體中文](README.zh-TW.md)

在 Windows 上用一张 10 GB 的 RTX 3080 离线运行 Fish Audio Drama 3 的 35B 模型。CLI 和 ComfyUI 节点共用 `exactbatch` 引擎，保留原始 FP8 专家、FP32 缩放系数和 BF16 主干。

[![RTX 3080 三句实测。本地 FP8 逐句生成耗时 401.59 秒，公开 Alpha 批量生成耗时 50.09 秒，这组记录相差 8.02 倍。](docs/figures/speed-zh-CN.svg)](docs/Benchmark.md)

**同样 15.60 秒的语音，这次少等了约 5 分 51 秒。** 本地基准逐句生成共用 401.59 秒，公开 Alpha 批量生成用时 50.09 秒，生成时间减少 87.53%。两次使用同一台电脑、模型权重、合成参考音、台词和种子。可用内存和缓存容量不同，计时均不含启动和参考音编码。

[下载源码](https://github.com/SloppyDogCH/V5-Max-FP8/archive/refs/heads/main.zip) · [安装步骤](#安装) · [历代测试和限制](docs/Benchmark.md) · [实测数据](docs/benchmark-data.json)

## 加速后，声音变了吗？

两句普通话和一句日语共 **688,128 个浮点音频样本、3,360 个语音码本值**，全部与本地基准一致。橙线显示逐样本相减的结果，三句的最大绝对误差都是零。

![三句语音的原始波形与 Alpha 波形对比。每句的差值都是水平零线。](docs/figures/pcm-zh-CN.svg)

## 10 GB 显存怎样运行 38.58 GB 的模型？

模型每层选用八个专家。V5 Max 提前从 NVMe 读取可能用到的权重，缓存在系统内存中，再把实际选中的权重分段送往显卡。这次显存缓存同时可容纳 **823 个专家**，模型仍可选用全部 10,240 个专家，无需再次量化。

![NVMe 上有 10,240 个专家，这次内存缓存有 1,160 个位置，显存缓存有 823 个位置。](docs/figures/memory-zh-CN.svg)

8.04% 是显存缓存容量占专家总数的比例。主干、Codec 和计算缓冲区也会使用显存。[查看推理架构](docs/Architecture.md)

## 安装

阅读 [NOTICE](NOTICE)、[模型许可](licenses/FISH-AUDIO.txt) 和 [来源清单](docs/Provenance.md)。测试环境为 Windows x64、RTX 3080 10 GB、32 GB 内存、i7-12700F 和 NVMe。需要 AVX2、NVIDIA 驱动、CUDA Toolkit、Visual Studio 2022 x64 C++ 工具、Windows SDK 和 uv。建议在本地 NTFS 短路径下安装。

PowerShell 进入解压目录后，选择一种安装方式。两种方式都会下载固定版本的程序和依赖。

~~~powershell
# 读取现有的官方原始分片，另留约 85 GB
.\Install.cmd --source "E:\Models\drama-3"

# 从官方获取完整模型，预留约 125 GB
.\Install.cmd --download
~~~

模型目录需包含 [清单](tools/model.json) 中的全部原始文件。安装程序在 .local 下创建独立环境、编译 DLL、转换模型并校验专家缓存。

## 试用

双击 Run.cmd，或将自己的 UTF-8 JSON 拖到它上面。复制 [tts.json](examples/tts.json) 可修改台词。每项一行，seed 是实际使用的种子，lang 仅供记录。无参考音时每句音色可能不同。

复制 [voice.json](examples/voice.json) 可指定有权使用的录音和准确逐字稿。相对路径从 JSON 所在目录解析。输入限制为单声道或双声道、8–192 kHz、最长 90 秒。长参考音的实际能力受硬件限制。

打开 .local/outputs 最新的时间目录，检查 total.json 后播放 001.wav。原始输出为 44.1 kHz 单声道浮点 WAV。台词、声线信息、码本和路由文件请留在本机。

双击 Start-ComfyUI.cmd，等启动完成后打开 [本地界面](http://127.0.0.1:18295)，拖入 [工作流](examples/ComfyUI.json)。将 Load Audio 连到 reference 时，还要填入逐字稿。界面使用 CPU，子进程使用 GPU。运行期间请避免其他重型 GPU 工作。

~~~powershell
.\Run.cmd doctor
.\Run.cmd validate .\examples\tts.json
.\Run.cmd run .\examples\tts.json
.\Run.cmd verify
~~~

doctor 检查环境和文件记录，verify 重新读取大文件。若超时或资源不足，等其他任务结束后重试。图形资源释放时可能出现 PyTorch 警告。[实测说明](docs/Benchmark.md) 列出了验证范围。当前未验证多种显卡、长篇或实时播放。原创加速与集成程序采用 [GPL-3.0-only](LICENSE)，第三方材料各自保留原有许可。模型与 Codec 另受 [Fish Audio Community License 1.0](licenses/FISH-AUDIO.txt) 约束。
