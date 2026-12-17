"""ShuttleTrack Streamlit Web UI — Badminton Player Tracking & 2D Court Projection."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

from court_utils import CALIBRATION_PRESETS, draw_calibration_guide_2d
from tracker import process_video

BASE_DIR = Path(__file__).resolve().parent
VIDEOS_DIR = BASE_DIR / "videos"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

for d in (VIDEOS_DIR, MODELS_DIR, OUTPUTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

DISPLAY_WIDTH = 820


@st.cache_data(show_spinner=False)
def _read_first_frame_rgb(video_path_str: str) -> tuple[np.ndarray, int, int] | None:
    cap = cv2.VideoCapture(video_path_str)
    if not cap.isOpened():
        return None
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    h, w = frame.shape[:2]
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), w, h


def _draw_calibration_preview(
    rgb_frame: np.ndarray,
    corners_orig: list[tuple[float, float]],
    scale: float,
) -> Image.Image:
    h, w = rgb_frame.shape[:2]
    disp_w = int(round(w * scale))
    disp_h = int(round(h * scale))
    resized = cv2.resize(rgb_frame, (disp_w, disp_h))

    pts_disp = [(int(round(x * scale)), int(round(y * scale))) for x, y in corners_orig]
    for idx, (px, py) in enumerate(pts_disp):
        cv2.circle(resized, (px, py), 7, (255, 60, 60), -1)
        cv2.circle(resized, (px, py), 9, (255, 255, 255), 2)
        cv2.putText(
            resized,
            str(idx + 1),
            (px + 10, py - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 230, 0),
            2,
            cv2.LINE_AA,
        )

    if len(pts_disp) >= 2:
        arr = np.array(pts_disp, dtype=np.int32)
        cv2.polylines(
            resized,
            [arr],
            isClosed=(len(pts_disp) == 4),
            color=(0, 255, 160),
            thickness=2,
            lineType=cv2.LINE_AA,
        )

    return Image.fromarray(resized)


def _render_results(summary: dict) -> None:
    st.divider()
    st.subheader("📊 分析結果與 2D 球場視覺化")

    c1, c2, c3 = st.columns(3)
    mode = summary.get("match_mode", "singles")
    mode_text = "單打（固定 2 位）" if mode == "singles" else "雙打（固定 4 位）"
    c1.metric("分析賽制", mode_text)
    c2.metric("累計總跑動距離", f"{summary['total_distance_m']} m")
    c3.metric("分析總幀數", f"{summary['processed_frames']} frames")

    st.markdown("#### 🎥 雙畫面同步追蹤影片（左：球員軌跡 ｜ 右：2D 球場即時投影）")
    tracked_video = Path(summary["tracked_video"])
    if tracked_video.exists():
        st.video(str(tracked_video))
    else:
        st.warning("找不到輸出影片檔案。")

    col_heat, col_trail, col_table = st.columns([1, 1, 1.1])
    with col_heat:
        st.markdown("#### 🔥 2D 站位熱區圖")
        heat_path = Path(summary["heatmap_image"])
        if heat_path.exists():
            st.image(str(heat_path), use_container_width=True)

    with col_trail:
        st.markdown("#### 🧭 全場移動軌跡總覽")
        trail_path = Path(summary["trails_image"])
        if trail_path.exists():
            st.image(str(trail_path), use_container_width=True)

    with col_table:
        st.markdown("#### 🏃 球員跑動數據統計")
        players = summary.get("players", [])
        if players:
            st.dataframe(
                [
                    {
                        "球員 ID": p["player_id"],
                        "跑動距離 (公尺)": p["distance_m"],
                        "追蹤幀數": p["frames_tracked"],
                    }
                    for p in players
                ],
                use_container_width=True,
                hide_index=True,
            )
            chart_data = {p["player_id"]: p["distance_m"] for p in players}
            st.bar_chart(chart_data)
        else:
            st.info("未偵測到球場內的球員移動資料。")


def main() -> None:
    st.set_page_config(
        page_title="ShuttleTrack — 羽球場球員動態軌跡分析系統",
        page_icon="🏸",
        layout="wide",
    )

    st.title("🏸 ShuttleTrack — 羽球場球員動態軌跡與 2D 場地投影系統")
    st.caption("結合 YOLO 物件偵測、ByteTrack 多目標追蹤與 OpenCV 透視變換（Homography）")

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.header("⚙️ 系統設定")

        # Model selection
        custom_models = sorted(MODELS_DIR.glob("*.pt"))
        model_options = [str(p) for p in custom_models] + ["yolov8n.pt", "yolov8s.pt"]
        selected_model = st.selectbox(
            "選擇偵測模型 (.pt)",
            options=model_options,
            index=0,
            help="將 Colab 訓練好的 best.pt 放進 models/ 資料夾後，會自動優先顯示在最上方。",
        )

        st.divider()
        st.subheader("🎬 影片來源")
        uploaded = st.file_uploader("直接上傳羽球影片", type=["mp4", "mov", "avi"])
        if uploaded is not None:
            dest = VIDEOS_DIR / uploaded.name
            if not dest.exists():
                dest.write_bytes(uploaded.read())
                st.success(f"已儲存至 videos/{uploaded.name}")

        video_files = sorted(
            [p for p in VIDEOS_DIR.iterdir() if p.suffix.lower() in {".mp4", ".mov", ".avi"}]
        )
        selected_video: Path | None = None
        if video_files:
            selected_video = st.selectbox(
                "選擇要分析的影片 (videos/)",
                options=video_files,
                format_func=lambda p: p.name,
            )
        else:
            st.info("請將羽球影片放進 `videos/` 資料夾，或從上方直接上傳。")

        st.divider()
        st.subheader("🎛️ 追蹤參數")
        match_mode = st.selectbox(
            "賽制模式（決定球員 ID 鎖定方式）",
            options=["singles", "doubles"],
            index=0,
            format_func=lambda m: (
                "單打模式（固定鎖定遠/近 2 位球員）"
                if m == "singles"
                else "雙打模式（固定鎖定遠/近 4 位球員）"
            ),
            help="依網子上下半場固定鎖定 2 位或 4 位球員，斷訊重連或重播剪接後會自動接回最近球員，不會暴增人數。",
        )
        conf_threshold = st.slider("偵測信心門檻 (Confidence)", 0.15, 0.80, 0.35, 0.05)
        court_margin_m = st.slider(
            "場地邊界容許寬度 (公尺)",
            -0.4,
            0.6,
            -0.15,
            0.05,
            help="負值（如 -0.15）代表必須確實站在線內 15 公分以上，可嚴格排除貼著邊線走動的路人。",
        )
        trail_length = st.slider("動態軌跡尾巴長度 (幀數)", 10, 120, 45, 5)
        frame_stride = st.selectbox(
            "跳幀加速（Demo 時可加快處理）",
            options=[1, 2, 3],
            index=0,
            format_func=lambda n: "1 (逐幀處理，最精準)" if n == 1 else f"每 {n} 幀處理一次",
        )
        max_frames = st.number_input(
            "最大處理幀數（0 = 整支影片）",
            min_value=0,
            max_value=10000,
            value=0,
            step=100,
        )

        # Saved results loader for fast Demo (newest first)
        saved_stats = sorted(
            OUTPUTS_DIR.glob("*_stats.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if saved_stats:
            st.divider()
            st.subheader("📂 已完成的分析紀錄")
            picked_stat = st.selectbox(
                "快速載入歷史成果",
                options=saved_stats,
                format_func=lambda p: p.stem.replace("_stats", ""),
            )
            if st.button("載入此紀錄結果", use_container_width=True):
                st.session_state["last_summary"] = json.loads(
                    picked_stat.read_text(encoding="utf-8")
                )

    # ---------------- Main Area ----------------
    if selected_video is None:
        st.info("👈 請先從左側「上傳影片」或將羽球影片放入 `C:\\Projects\\shuttle-track\\videos\\`。")
        if "last_summary" in st.session_state:
            _render_results(st.session_state["last_summary"])
        return

    # Reset calibration corners when switching videos
    if st.session_state.get("active_video") != str(selected_video):
        st.session_state["active_video"] = str(selected_video)
        st.session_state["corners"] = []
        st.session_state["last_click"] = None

    frame_data = _read_first_frame_rgb(str(selected_video))
    if frame_data is None:
        st.error(f"無法讀取影片第一幀：{selected_video.name}")
        return

    first_rgb, orig_w, orig_h = frame_data
    scale = min(1.0, DISPLAY_WIDTH / float(orig_w))

    st.subheader("Step 1：選擇校正模式並點選球場 4 個基準點")
    preset_keys = list(CALIBRATION_PRESETS.keys())
    calib_mode = st.selectbox(
        "選擇球場拍攝範圍（依據影片實際看得到的線條挑選）",
        options=preset_keys,
        format_func=lambda k: CALIBRATION_PRESETS[k]["label"],
    )
    if st.session_state.get("active_calib_mode") != calib_mode:
        st.session_state["active_calib_mode"] = calib_mode
        st.session_state["corners"] = []
        st.session_state["last_click"] = None

    preset_info = CALIBRATION_PRESETS[calib_mode]
    corner_labels = preset_info["corner_names"]
    st.caption(f"💡 {preset_info['desc']}")
    st.write(
        "請依序點擊以下 4 個位置："
        + " → ".join(f"`{name}`" for name in corner_labels)
    )

    corners: list[tuple[float, float]] = st.session_state.get("corners", [])

    col_img, col_ctrl = st.columns([3, 1])
    with col_img:
        preview_img = _draw_calibration_preview(first_rgb, corners, scale)
        click = streamlit_image_coordinates(
            preview_img,
            width=preview_img.width,
            image_format="JPEG",
            key="calib_canvas",
        )
        if click is not None and len(corners) < 4:
            click_xy = (click["x"], click["y"])
            if click_xy != st.session_state.get("last_click"):
                st.session_state["last_click"] = click_xy
                orig_pt = (click["x"] / scale, click["y"] / scale)
                corners.append(orig_pt)
                st.session_state["corners"] = corners
                st.rerun()

    with col_ctrl:
        guide_bgr = draw_calibration_guide_2d(calib_mode)
        guide_rgb = cv2.cvtColor(guide_bgr, cv2.COLOR_BGR2RGB)
        st.image(guide_rgb, caption="📌 點選順序範例圖 (1 → 2 → 3 → 4)", width=210)
        st.markdown("**目前校正進度**")
        for i, label in enumerate(corner_labels):
            if i < len(corners):
                cx, cy = corners[i]
                st.success(f"✅ {label}\n({int(cx)}, {int(cy)})")
            else:
                st.write(f"⬜ {label}")

        col_undo, col_clear = st.columns(2)
        with col_undo:
            if st.button("↩️ 退回上一步", disabled=len(corners) == 0, use_container_width=True):
                corners.pop()
                st.session_state["corners"] = corners
                st.rerun()
        with col_clear:
            if st.button("🔄 清除全部", disabled=len(corners) == 0, use_container_width=True):
                st.session_state["corners"] = []
                st.session_state["last_click"] = None
                st.rerun()

        st.markdown("---")
        ready = len(corners) == 4
        run_clicked = st.button(
            "🚀 開始執行追蹤與 2D 投影",
            type="primary",
            disabled=not ready,
            use_container_width=True,
        )
        quick_clicked = st.button(
            "⚡ 快速試跑前 150 幀（驗證邊界）",
            disabled=not ready,
            use_container_width=True,
            help="先跑前 5 秒確認沒有抓到場外路人，不用等整支跑完。",
        )
        if not ready:
            st.caption("請先在左側圖片點滿 4 個球場角落即可開始。")

    if (run_clicked or quick_clicked) and ready:
        effective_max_frames = 150 if quick_clicked else int(max_frames)
        progress_bar = st.progress(0.0, text="正在載入模型與分析影片...")

        def _on_progress(cur: int, total: int) -> None:
            ratio = min(1.0, cur / float(max(1, total)))
            progress_bar.progress(ratio, text=f"分析進度：{cur} / {total} 幀 ({int(ratio * 100)}%)")

        with st.spinner("正在執行球員偵測、ByteTrack 追蹤與 2D 場地投影..."):
            summary = process_video(
                video_path=selected_video,
                model_path=selected_model,
                court_corners=corners,
                output_dir=OUTPUTS_DIR,
                calibration_mode=calib_mode,
                match_mode=match_mode,
                conf_threshold=conf_threshold,
                court_margin_m=court_margin_m,
                trail_length=trail_length,
                frame_stride=int(frame_stride),
                max_frames=effective_max_frames,
                progress_callback=_on_progress,
            )
        progress_bar.progress(1.0, text="分析完成！")
        st.session_state["last_summary"] = summary
        st.rerun()

    if "last_summary" in st.session_state:
        _render_results(st.session_state["last_summary"])


if __name__ == "__main__":
    main()
