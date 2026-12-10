# 🏸 ShuttleTrack — 羽球場球員動態軌跡追蹤與 2D 空間投影分析系統

> **課程**：115-1 人工智慧影像判釋應用  
> **作者**：1160521901 吳佳蓉  
> **歷程報告**：請開啟專案根目錄下的 [`report.html`](report.html)

---

## ✨ 系統功能特色

* **客製化羽球球員偵測模型（`models/best.pt`）**：基於 Roboflow Universe 開源資料集（`badminton-players-detection` v13，1,022 張影像）於 Google Colab T4 GPU 訓練 `YOLOv8s`（50 Epochs，`mAP50 ≈ 0.89`）。
* **4 種球場視角校正模式 ＋ 即時範例圖**：支援「全場外框」、「半場外框（網線至底線）」、「跨網核心區」與「前發球區」，滑鼠點擊 4 個交點即可完成透視變換（Homography）校正。
* **穩定球員追蹤與防呆機制**：
  * **單打半場 ID 鎖定**：依網子遠近半場鎖定 `Player 1` / `Player 2`，避免重播剪接或短暫遮擋導致 ID 分裂。
  * **球場 ROI 過濾 ＋ 每半場最大框篩選**：自動排除場外觀眾、線審與網柱誤判。
  * **瞬移自動斷線（Jump Break）**：單幀移動超過 1.8 公尺自動斷開重繪，不產生跨場斜線。
* **視覺化成果輸出**：即時合成「左：原影片追蹤與腳底軌跡 ｜ 右：2D 羽球場俯視投影」H.264 影片，並產出 **2D 站位熱區圖（Heatmap）** 與 **跑動距離統計（公尺）**。

---

## 🚀 本機執行方式（Windows + Git Bash）

```bash
# 1. 建立並啟動虛擬環境
/c/Python/Python313/python -m venv env
source env/Scripts/activate

# 2. 安裝相依套件
pip install -r requirements.txt

# 3. 啟動 Streamlit 互動網頁系統
streamlit run app.py
```

將待分析的羽球影片放入 `videos/` 資料夾（或於網頁左側直接上傳），即可開始校正與追蹤分析。

---

## 📁 專案目錄結構

```text
shuttle-track/
├── app.py               # Streamlit 網頁互動介面
├── tracker.py           # YOLO + ByteTrack 追蹤與 2D 投影引擎
├── court_utils.py       # 標準 BWF 2D 球場繪製、Homography 與熱區圖
├── train_colab.ipynb    # Google Colab T4 GPU 模型訓練筆記本
├── report.html          # 單頁式開發歷程報告網頁
├── models/best.pt       # 訓練完成之 YOLOv8s 羽球球員偵測權重
├── records/             # 訓練曲線、混淆矩陣與開發過程截圖
├── videos/              # 測試用羽球影片（不納入 Git 版控）
└── outputs/             # 追蹤輸出影片、熱區圖與統計結果
```

---

## 🙏 資料來源致謝

* 訓練資料集來自 Roboflow Universe：`hongy20/badminton-players-detection-gwgb1`（CC BY 4.0）
