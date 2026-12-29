# V5 Max 保真版

**Built with Fish Audio** · 0.1.0-alpha.1 · 公开测试版 · [GPL-3.0-only](LICENSE)

本项目为 Fish Audio Drama 3 提供单卡离线推理加速。保留原始 FP8 专家、FP32 缩放系数和 BF16 主干，通过显存、内存和 NVMe 读取调度权重。当前仅开放 exactbatch 模式。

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
