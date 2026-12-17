# 🏸 ShuttleTrack — 羽球場球員動態軌跡追蹤與 2D 空間投影分析系統

> **課程**：115-1 人工智慧影像判釋應用  
> **作者**：1160521901 吳佳蓉  
> **開發歷程與實測報告**：
> - 🌐 **線上閱讀（GitHub Pages）**：[`https://aa135tad.github.io/shuttle-track/report.html`](https://aa135tad.github.io/shuttle-track/report.html) *（需於 GitHub Repo `Settings → Pages` 啟用 `main` 分支）*
> - 📄 **本機開啟**：直接點開根目錄下的 [`report.html`](report.html)

---

## 📊 最新實測成果預覽（12/14–12/15）

已完成 **8 支實測影片**（1 支單打全場 + 7 支自錄半場雙打，最長 7,277 幀 / 30 FPS）端到端驗證：

| 實測組別 | 賽制 | 處理幀數 / FPS | 累計總跑動距離 | 2D 熱區圖預覽 |
| :--- | :--- | :--- | :--- | :--- |
| `510666dd-...9b2e.mp4` | 單打 | 1,329 幀 / 30.0 | **159.56 m**（P1: 65.56 m / P2: 94.0 m） | [`_heatmap.png`](outputs/510666dd-fbb2-4b37-95ea-ed01ccc49b2e_heatmap.png) ｜ [`_trails.png`](outputs/510666dd-fbb2-4b37-95ea-ed01ccc49b2e_trails.png) |
| `261202_Left_BM3.mp4` | 雙打 | 7,277 幀 / 30.0 | **535.46 m**（P3: 291.7 m / P4: 243.76 m） | [`_heatmap.png`](outputs/261202_Left_BM3_heatmap.png) ｜ [`_trails.png`](outputs/261202_Left_BM3_trails.png) |

---

## ✨ 系統功能特色

* **客製化羽球球員偵測模型（`models/best.pt`）**：基於 Roboflow Universe 開源資料集（`badminton-players-detection` v13，1,022 張影像）於 Google Colab T4 GPU 訓練 `YOLOv8s`（50 Epochs，`mAP50 ≈ 0.89`）。
* **6 種球場視角校正模式 ＋ 即時 2D 範例圖**：支援「全場外框」、「半場外框」、「跨網核心區」、「前發球區」，以及專為裁切／斜拍影片設計的「半場發球內框（3.96m × 5.18m）」與「單邊半格發球區（2.59m × 3.96m）」；滑鼠點擊 4 個交點（支援單步退回）即可完成透視變換（Homography）。
* **單打／雙打穩定追蹤與防呆機制**：
  * **單打／雙打半場 ID 鎖定**：依網子遠近半場固定鎖定 2 位（單打）或 4 位（雙打）球員，斷訊重連或剪接重播後自動接回最近球員，不分裂 ID。
  * **球場 ROI 過濾 ＋ 邊界容許寬度（`court_margin_m`）**：預設嚴格過濾邊線內 15 公分（`-0.15m`）與每半場最大框篩選，自動排除場外觀眾、貼線路人與線審。
  * **瞬移自動斷線（Jump Break）**：單幀移動超過 1.8 公尺自動斷開重繪，不產生跨場斜線。
  * **⚡ 快速試跑前 150 幀**：可先跑前 5 秒確認邊界與校正無誤，再執行全片分析。
* **視覺化成果輸出**：即時合成「左：原影片追蹤與腳底軌跡 ｜ 右：2D 羽球場俯視投影」H.264 影片，並產出 **2D 站位熱區圖（Heatmap）**、**全場移動軌跡圖（Trails）** 與 **跑動距離統計（公尺）**。

---

## 🚀 快速安裝與啟動（開箱即用）

> **前置需求**：本機需已安裝 **Python 3.10 以上版本**（建議 3.11～3.13，Windows 安裝時請勾選 `Add Python to PATH`）。

### 方法一：Windows 一鍵安裝與啟動（推薦）
1. 解壓縮本專案資料夾後，直接雙擊根目錄下的 **`start_app.bat`**。
2. **首次執行**會自動建立 `env` 虛擬環境並安裝 `requirements.txt` 相依套件（需連網，約 1～3 分鐘）。
3. 安裝完成後會自動開啟瀏覽器進入 Streamlit 系統介面。

### 方法二：手動指令執行（Windows PowerShell / Git Bash / macOS / Linux）
```bash
# 1. 建立並啟動虛擬環境
python -m venv env
# Windows PowerShell: .\env\Scripts\Activate.ps1
# Windows Git Bash:   source env/Scripts/activate
# macOS / Linux:      source env/bin/activate

# 2. 安裝相依套件
pip install -r requirements.txt

# 3. 啟動 Streamlit 互動網頁系統
streamlit run app.py
```

---

## 🎬 使用流程
1. 開啟系統後，於左側邊欄選擇**影片來源**（直接拖曳上傳 `.mp4` / `.mov` / `.avi`，或選取 `videos/` 內的影片）。
2. 選擇 **賽制模式**（單打 / 雙打）與 **校正模式**（依影片拍到的球場範圍選擇對應的 4 個點）。
3. 在首幀畫面上依序點擊 4 個交點完成校正（點錯可按單步退回）。
4. 建議先點擊 **「⚡ 快速試跑前 150 幀」** 確認追蹤無誤後，再點擊 **「開始完整分析」**，完成後即可於網頁檢視雙畫面追蹤影片、熱區圖與跑動距離統計（輸出檔案會自動存於 `outputs/`）。

---

## 📁 專案目錄結構

```text
shuttle-track/
├── app.py               # Streamlit 網頁互動介面
├── tracker.py           # YOLO + ByteTrack 追蹤與 2D 投影引擎
├── court_utils.py       # 標準 BWF 2D 球場繪製、Homography、6 種校正與熱區圖
├── convert_videos.py    # 影片轉檔前處理輔助腳本
├── start_app.bat        # Windows 一鍵建置環境與啟動腳本
├── requirements.txt     # Python 相依套件清單
├── train_colab.ipynb    # Google Colab T4 GPU 模型訓練筆記本
├── report.html          # 單頁式開發歷程與實測成果報告網頁
├── models/best.pt       # 訓練完成之 YOLOv8s 羽球球員偵測權重
├── records/             # 訓練曲線、混淆矩陣與資料集截圖
├── videos/              # 使用者自行放入之待分析羽球影片
└── outputs/             # 追蹤輸出影片、熱區圖、軌跡圖與統計 JSON
```

---

## 🙏 資料來源致謝

* 訓練資料集來自 Roboflow Universe：`hongy20/badminton-players-detection-gwgb1`（CC BY 4.0）
