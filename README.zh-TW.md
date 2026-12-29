# V5 Max 保真版

**Built with Fish Audio** · 0.1.0-alpha.1 · [GPL-3.0-only](LICENSE) · [English](README.md) · [简体中文](README.zh-CN.md)

在 Windows 上用一張 10 GB 的 RTX 3080 離線運行 Fish Audio Drama 3 的 35B 模型。CLI 和 ComfyUI 節點共用 `exactbatch` 引擎，保留原始 FP8 專家、FP32 區塊縮放係數與 BF16 主幹。

[![RTX 3080 三句實測。本機 FP8 逐句生成需 401.59 秒，公開 Alpha 批次生成需 50.09 秒，這組紀錄相差 8.02 倍。](docs/figures/speed-zh-TW.svg)](docs/Benchmark.md)

**同樣 15.60 秒的語音，這次少等了約 5 分 51 秒。** 本機基準逐句生成合計 401.59 秒，公開 Alpha 一批完成只需 50.09 秒，生成時間減少 87.53%。兩次使用同一台電腦、模型權重、合成參考音、台詞及種子。可用記憶體和快取容量不同，計時均不含啟動與參考音編碼。

[下載原始碼](https://github.com/SloppyDogCH/V5-Max-FP8/archive/refs/heads/main.zip) · [安裝步驟](#從原始碼安裝) · [歷代測試與限制](docs/Benchmark.md) · [實測數據](docs/benchmark-data.json)

## 加速後，聲音有變嗎？

兩句普通話和一句日語共 **688,128 個浮點音訊樣本、3,360 個語音碼本值**，全部與本機基準一致。橙線顯示逐樣本相減的結果，三句的最大絕對誤差都是零。

![三句語音的原始波形與 Alpha 波形對照。每句的差值都是水平零線。](docs/figures/pcm-zh-TW.svg)

## 10 GB 顯存怎樣運行 38.58 GB 的模型？

模型每層選用八個專家。V5 Max 預先從 NVMe 讀取可能用到的權重，暫存於系統記憶體，再把實際選中的權重分段送往顯示卡。這次顯存快取同時可存放 **823 個專家**，模型仍可選用全部 10,240 個專家，無須再次量化。

![NVMe 上有 10,240 個專家，本次記憶體快取有 1,160 個位置，顯存快取有 823 個位置。](docs/figures/memory-zh-TW.svg)

8.04% 是顯存快取容量佔專家總數的比例。主幹、Codec 和運算緩衝區也會使用顯存。[查看推理架構](docs/Architecture.md)

## 安裝後試聽

1. 雙擊 Run.cmd 生成普通話和日語各一句。也可以把自己的 UTF-8 JSON 拖進去。
2. 打開 .local/outputs 下最新的時間資料夾，確認存在 total.json，播放 001.wav、002.wav。每次建立新目錄。
3. 需要改稿時，複製 [tts.json](examples/tts.json)，每個 text 放一句，seed 是實際種子。lang 只供記錄。沒有參考音時，兩句可能使用不同聲線。
4. 需要固定聲線時，複製 [voice.json](examples/voice.json)，填入有權使用的錄音和準確逐字稿。相對路徑從 JSON 所在目錄計算。支援單聲道或雙聲道，8–192 kHz。輸入上限設為 90 秒，保留完整內容並按上游規則處理首尾靜音。長參考音仍受硬體限制。

原始輸出為 44.1 kHz 單聲道浮點 WAV，未套用後製。每句另外保存台詞、計時、碼本和專家路由。這些檔案和聲線資料請留在本機。

## ComfyUI

雙擊 Start-ComfyUI.cmd，待啟動後開啟 [本機介面](http://127.0.0.1:18295)，拖入 [ComfyUI.json](examples/ComfyUI.json)。上方輸入台詞，下方填寫選用的錄音逐字稿。使用聲音複製時，把 Load Audio 接到 reference 並填好逐字稿。按執行後可直接預聽。保真比對請用原始 WAV。

介面以 CPU 模式執行，推理由獨立 CUDA 程序完成。使用完畢可在啟動視窗按 Ctrl+C。此版本僅使用自己的環境，不會更改其他 ComfyUI 安裝。多個工作仍會競爭同一張顯示卡，請錯開使用。

## 從原始碼安裝

先讀 [NOTICE](NOTICE)、[模型授權](licenses/FISH-AUDIO.txt) 和 [來源清單](docs/Provenance.md)。本機驗收對象為 Windows x64、RTX 3080 10 GB、32 GB RAM、i7-12700F 與 NVMe。需要支援 AVX2 的處理器、NVIDIA 驅動、CUDA Toolkit、Visual Studio 2022 的 x64 C++ 工具和 Windows SDK，以及 uv。實測 CUDA Toolkit 13.2。建議在本機 NTFS 的短路徑中安裝。

在解壓目錄開啟 PowerShell，從以下兩種方式選一種。兩者都會下載固定版本的程式和相依套件。

~~~powershell
# 使用已有的官方原始分片，另外預留約 85 GB
.\Install.cmd --source "E:\Models\drama-3"

# 或由官方取得固定版本的模型，預留約 125 GB
.\Install.cmd --download
~~~

[模型清單](tools/model.json) 列出所需的 15 個分片、索引、設定、Codec 及授權檔。安裝會核對雜湊、編譯 DLL、串流轉換，並讀回快取逐段比對。完成後可執行以下檢查。

~~~powershell
.\Run.cmd doctor
.\Run.cmd validate .\examples\tts.json
.\Run.cmd run .\examples\tts.json
.\Run.cmd verify
~~~

doctor 快速檢查環境、DLL 和權重紀錄。verify 會重新讀取大型檔案。發生中斷時，先檢查 .local 內的 .part 或 .building 檔案，確定沒有工作在執行，再把未完成的檔案另存後重試。顯存不足或路由等待逾時時，請等其他負載結束再重跑。程式不會自動卸載其他服務的模型。

## 驗收範圍

[實測與限制](docs/Benchmark.md) · [技術設計](docs/Architecture.md) · [程式來源與授權範圍](docs/Provenance.md)

尚未驗證多款顯示卡、長篇、多角色接戲或即時播放。圖形資源釋放時可能出現 PyTorch 警告。只採用正常結束且有 total.json 的工作。原創加速與整合程式採用 [GPL-3.0-only](LICENSE)，第三方材料各自保留原有授權。模型和 Codec 另受 [Fish Audio Community License 1.0](licenses/FISH-AUDIO.txt) 規範。請勿分享含模型和個人錄音的安裝目錄。
