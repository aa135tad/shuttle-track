"""Badminton 2D court rendering, homography projection, and heatmap utilities."""

from __future__ import annotations

import cv2
import numpy as np

# Standard BWF badminton court dimensions (in meters)
COURT_WIDTH_M = 6.10
COURT_LENGTH_M = 13.40
PIXELS_PER_METER = 50
MARGIN_PX = 45

CANVAS_W = int(round(COURT_WIDTH_M * PIXELS_PER_METER)) + 2 * MARGIN_PX
CANVAS_H = int(round(COURT_LENGTH_M * PIXELS_PER_METER)) + 2 * MARGIN_PX

# 2D court corner targets in order: Top-Left, Top-Right, Bottom-Right, Bottom-Left
COURT_CORNERS_2D = np.array(
    [
        [MARGIN_PX, MARGIN_PX],
        [MARGIN_PX + COURT_WIDTH_M * PIXELS_PER_METER, MARGIN_PX],
        [
            MARGIN_PX + COURT_WIDTH_M * PIXELS_PER_METER,
            MARGIN_PX + COURT_LENGTH_M * PIXELS_PER_METER,
        ],
        [MARGIN_PX, MARGIN_PX + COURT_LENGTH_M * PIXELS_PER_METER],
    ],
    dtype=np.float32,
)

# Distinct BGR palette for tracked players
PALETTE_BGR = [
    (0, 215, 255),   # Gold
    (255, 144, 30),  # Dodger Blue
    (80, 220, 100),  # Emerald
    (180, 105, 255), # Hot Pink
    (0, 140, 255),   # Orange
    (255, 255, 0),   # Cyan
]


def _m_to_px(x_m: float, y_m: float) -> tuple[int, int]:
    """Convert court meter coordinates to 2D canvas pixel coordinates."""
    px = int(round(MARGIN_PX + x_m * PIXELS_PER_METER))
    py = int(round(MARGIN_PX + y_m * PIXELS_PER_METER))
    return px, py


def get_player_color(track_id: int) -> tuple[int, int, int]:
    """Return a consistent BGR color for a given track ID."""
    return PALETTE_BGR[int(track_id) % len(PALETTE_BGR)]


def draw_badminton_court_2d() -> np.ndarray:
    """Draw a clean top-down 2D badminton court canvas."""
    canvas = np.full((CANVAS_H, CANVAS_W, 3), (38, 84, 42), dtype=np.uint8)

    # Inner court surface
    tl = _m_to_px(0.0, 0.0)
    br = _m_to_px(COURT_WIDTH_M, COURT_LENGTH_M)
    cv2.rectangle(canvas, tl, br, (52, 128, 62), thickness=-1)

    line_color = (245, 245, 245)
    t = 2

    # Outer doubles boundary
    cv2.rectangle(canvas, tl, br, line_color, thickness=t)

    # Singles sidelines (0.46 m inward)
    cv2.line(canvas, _m_to_px(0.46, 0.0), _m_to_px(0.46, COURT_LENGTH_M), line_color, t)
    cv2.line(
        canvas,
        _m_to_px(COURT_WIDTH_M - 0.46, 0.0),
        _m_to_px(COURT_WIDTH_M - 0.46, COURT_LENGTH_M),
        line_color,
        t,
    )

    # Doubles long service lines (0.76 m from backlines)
    cv2.line(canvas, _m_to_px(0.0, 0.76), _m_to_px(COURT_WIDTH_M, 0.76), line_color, t)
    cv2.line(
        canvas,
        _m_to_px(0.0, COURT_LENGTH_M - 0.76),
        _m_to_px(COURT_WIDTH_M, COURT_LENGTH_M - 0.76),
        line_color,
        t,
    )

    # Short service lines (1.98 m from net at y = 6.70 m)
    half_len = COURT_LENGTH_M / 2.0
    cv2.line(
        canvas,
        _m_to_px(0.0, half_len - 1.98),
        _m_to_px(COURT_WIDTH_M, half_len - 1.98),
        line_color,
        t,
    )
    cv2.line(
        canvas,
        _m_to_px(0.0, half_len + 1.98),
        _m_to_px(COURT_WIDTH_M, half_len + 1.98),
        line_color,
        t,
    )

    # Center lines (excluding service-to-net zone)
    mid_x = COURT_WIDTH_M / 2.0
    cv2.line(canvas, _m_to_px(mid_x, 0.0), _m_to_px(mid_x, half_len - 1.98), line_color, t)
    cv2.line(
        canvas,
        _m_to_px(mid_x, half_len + 1.98),
        _m_to_px(mid_x, COURT_LENGTH_M),
        line_color,
        t,
    )

    # Net line (dashed look / thicker highlight)
    cv2.line(
        canvas,
        _m_to_px(-0.2, half_len),
        _m_to_px(COURT_WIDTH_M + 0.2, half_len),
        (200, 230, 255),
        thickness=3,
    )

    return canvas


# Calibration presets: map 4 clicked video points to known 2D court coordinates (in meters)
CALIBRATION_PRESETS: dict[str, dict] = {
    "full_court": {
        "label": "全場雙打外框 (13.4m × 6.1m)",
        "desc": "適合完整拍到整座球場四個角落的影片。",
        "corners_m": [
            (0.0, 0.0),
            (COURT_WIDTH_M, 0.0),
            (COURT_WIDTH_M, COURT_LENGTH_M),
            (0.0, COURT_LENGTH_M),
        ],
        "corner_names": [
            "1. 遠端左外角",
            "2. 遠端右外角",
            "3. 近端右外角",
            "4. 近端左外角",
        ],
    },
    "half_court_near": {
        "label": "半場外框 — 網線至近端底線 (6.7m × 6.1m)",
        "desc": "適合學校或場邊只拍到「單邊半場」的影片。",
        "corners_m": [
            (0.0, COURT_LENGTH_M / 2.0),
            (COURT_WIDTH_M, COURT_LENGTH_M / 2.0),
            (COURT_WIDTH_M, COURT_LENGTH_M),
            (0.0, COURT_LENGTH_M),
        ],
        "corner_names": [
            "1. 網線下左側邊線交點",
            "2. 網線下右側邊線交點",
            "3. 近端右外角",
            "4. 近端左外角",
        ],
    },
    "far_to_near_service": {
        "label": "跨網核心區 — 遠端底線至近端前發球線 (8.68m × 6.1m)",
        "desc": "適合斜拍影片、近端底角被畫面切掉時使用（用近端前發球線兩側交點取代底角）。",
        "corners_m": [
            (0.0, 0.0),
            (COURT_WIDTH_M, 0.0),
            (COURT_WIDTH_M, COURT_LENGTH_M / 2.0 + 1.98),
            (0.0, COURT_LENGTH_M / 2.0 + 1.98),
        ],
        "corner_names": [
            "1. 遠端左外角",
            "2. 遠端右外角",
            "3. 近端「前發球線」右外緣交點",
            "4. 近端「前發球線」左外緣交點",
        ],
    },
    "net_to_service": {
        "label": "前發球區 — 網線至單邊前發球線 (1.98m × 6.1m)",
        "desc": "適合側斜拍影片、只看得到網線與單邊前發球線四個交點時使用。",
        "corners_m": [
            (0.0, COURT_LENGTH_M / 2.0),
            (COURT_WIDTH_M, COURT_LENGTH_M / 2.0),
            (COURT_WIDTH_M, COURT_LENGTH_M / 2.0 + 1.98),
            (0.0, COURT_LENGTH_M / 2.0 + 1.98),
        ],
        "corner_names": [
            "1. 網線遠端（裁判椅側）邊線交點",
            "2. 網線近端（攝影機側）邊線交點",
            "3. 近端「前發球線」攝影機側交點",
            "4. 近端「前發球線」裁判椅側交點",
        ],
    },
    "half_court_service_box": {
        "label": "半場發球內框 — 單打邊線 × 前後發球線 (3.96m × 5.18m)",
        "desc": "專為半場外角被切掉的影片設計！只需點選畫面中間最清楚的 4 個內框交點。",
        "corners_m": [
            (0.46, COURT_LENGTH_M / 2.0 + 1.98),
            (0.46, COURT_LENGTH_M - 0.76),
            (COURT_WIDTH_M - 0.46, COURT_LENGTH_M - 0.76),
            (COURT_WIDTH_M - 0.46, COURT_LENGTH_M / 2.0 + 1.98),
        ],
        "corner_names": [
            "1. 遠端單打線 × 前發球線交點",
            "2. 遠端單打線 × 雙打後發球線交點",
            "3. 近端單打線 × 雙打後發球線交點",
            "4. 近端單打線 × 前發球線交點",
        ],
    },
    "left_service_quarter": {
        "label": "單邊半格發球區 — 左側單打線 × 中線 (2.59m × 3.96m)",
        "desc": "專為被裁切的直式／特寫短片設計！只需點選單側左半格發球區的 4 個內角。",
        "corners_m": [
            (0.46, COURT_LENGTH_M / 2.0 + 1.98),
            (COURT_WIDTH_M / 2.0, COURT_LENGTH_M / 2.0 + 1.98),
            (COURT_WIDTH_M / 2.0, COURT_LENGTH_M - 0.76),
            (0.46, COURT_LENGTH_M - 0.76),
        ],
        "corner_names": [
            "1. 左側單打線 × 前發球線交點",
            "2. 中線 × 前發球線交點（T 字路口）",
            "3. 中線 × 雙打後發球線交點",
            "4. 左側單打線 × 雙打後發球線交點",
        ],
    },
}


def draw_calibration_guide_2d(preset_key: str = "full_court") -> np.ndarray:
    """Draw a visual 2D court diagram showing the 4 numbered click targets."""
    guide = draw_badminton_court_2d()
    preset = CALIBRATION_PRESETS.get(preset_key, CALIBRATION_PRESETS["full_court"])
    pts = [_m_to_px(x, y) for x, y in preset["corners_m"]]

    # Semi-transparent highlight over the selected calibration zone
    overlay = guide.copy()
    poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(overlay, [poly], (80, 220, 255))
    guide = cv2.addWeighted(overlay, 0.25, guide, 0.75, 0)
    cv2.polylines(guide, [poly], isClosed=True, color=(0, 230, 255), thickness=3, lineType=cv2.LINE_AA)

    # Mark numbered corners 1 -> 2 -> 3 -> 4
    for idx, (px, py) in enumerate(pts):
        cv2.circle(guide, (px, py), 16, (89, 122, 255), -1, lineType=cv2.LINE_AA)  # Coral in BGR
        cv2.circle(guide, (px, py), 16, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        cv2.putText(
            guide,
            str(idx + 1),
            (px - 6, py + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # Net label
    net_y = _m_to_px(0.0, COURT_LENGTH_M / 2.0)[1]
    cv2.putText(
        guide,
        "NET",
        (CANVAS_W // 2 - 22, net_y - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 245, 255),
        2,
        cv2.LINE_AA,
    )
    return guide


def compute_homography(
    src_points: list[tuple[float, float]],
    preset_key: str = "full_court",
) -> np.ndarray:
    """Compute perspective transform matrix from 4 video court points to 2D court."""
    if len(src_points) != 4:
        raise ValueError("Exactly 4 court corner points are required.")
    preset = CALIBRATION_PRESETS.get(preset_key, CALIBRATION_PRESETS["full_court"])
    dst_px = np.array([_m_to_px(x, y) for x, y in preset["corners_m"]], dtype=np.float32)
    src = np.array(src_points, dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst_px)


def project_point(homography: np.ndarray, point: tuple[float, float]) -> tuple[float, float]:
    """Project a single (x, y) pixel point onto the 2D court canvas."""
    pts = np.array([[[point[0], point[1]]]], dtype=np.float32)
    projected = cv2.perspectiveTransform(pts, homography)[0][0]
    return float(projected[0]), float(projected[1])


def is_2d_point_in_court(
    point_2d: tuple[float, float],
    margin_m: float = 0.2,
    half_court_only: bool = False,
) -> bool:
    """Return True if a projected 2D point falls within the court + margin_m."""
    margin_px = margin_m * PIXELS_PER_METER
    min_x = MARGIN_PX - margin_px
    max_x = MARGIN_PX + COURT_WIDTH_M * PIXELS_PER_METER + margin_px
    top_m = (COURT_LENGTH_M / 2.0) if half_court_only else 0.0
    min_y = MARGIN_PX + top_m * PIXELS_PER_METER - margin_px
    max_y = MARGIN_PX + COURT_LENGTH_M * PIXELS_PER_METER + margin_px
    return (min_x <= point_2d[0] <= max_x) and (min_y <= point_2d[1] <= max_y)


def pixels_to_meters(distance_px: float) -> float:
    """Convert 2D court pixel distance into meters."""
    return distance_px / float(PIXELS_PER_METER)


def render_2d_frame(
    base_court: np.ndarray,
    trajectories: dict[int, list[tuple[float, float]]],
    current_points: dict[int, tuple[float, float]],
) -> np.ndarray:
    """Render player trails and current positions onto a 2D court copy."""
    frame = base_court.copy()

    for track_id, pts in trajectories.items():
        if len(pts) < 2:
            continue
        color = get_player_color(track_id)
        arr = np.array([(int(round(x)), int(round(y))) for x, y in pts], dtype=np.int32)
        cv2.polylines(frame, [arr], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

    for track_id, (x, y) in current_points.items():
        color = get_player_color(track_id)
        cx = int(np.clip(round(x), 0, CANVAS_W - 1))
        cy = int(np.clip(round(y), 0, CANVAS_H - 1))
        cv2.circle(frame, (cx, cy), 9, color, thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 9, (255, 255, 255), thickness=2, lineType=cv2.LINE_AA)
        cv2.putText(
            frame,
            f"P{track_id}",
            (cx + 10, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return frame


def render_heatmap_2d(
    base_court: np.ndarray,
    all_points_2d: list[tuple[float, float]],
    sigma: float = 18.0,
) -> np.ndarray:
    """Generate a blended 2D player-position heatmap on the badminton court."""
    if not all_points_2d:
        return base_court.copy()

    acc = np.zeros((CANVAS_H, CANVAS_W), dtype=np.float32)
    for x, y in all_points_2d:
        ix = int(round(x))
        iy = int(round(y))
        if 0 <= ix < CANVAS_W and 0 <= iy < CANVAS_H:
            acc[iy, ix] += 1.0

    # Smooth spatial density
    acc = cv2.GaussianBlur(acc, (0, 0), sigmaX=sigma, sigmaY=sigma)
    max_val = float(acc.max())
    if max_val <= 0:
        return base_court.copy()

    norm = np.clip((acc / max_val) * 255.0, 0, 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(norm, cv2.COLORMAP_JET)

    # Blend only where density is meaningful so court lines stay crisp
    alpha = (acc / max_val) ** 0.7 * 0.72
    alpha_3 = np.repeat(alpha[:, :, np.newaxis], 3, axis=2)

    blended = (
        base_court.astype(np.float32) * (1.0 - alpha_3)
        + heatmap_color.astype(np.float32) * alpha_3
    )
    return np.clip(blended, 0, 255).astype(np.uint8)
