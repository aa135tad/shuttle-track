"""Core player detection, ByteTrack tracking, and 2D court projection pipeline."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Callable

import av
import cv2
import numpy as np
from ultralytics import YOLO

from court_utils import (
    COURT_LENGTH_M,
    MARGIN_PX,
    PIXELS_PER_METER,
    compute_homography,
    draw_badminton_court_2d,
    get_player_color,
    is_2d_point_in_court,
    pixels_to_meters,
    project_point,
    render_2d_frame,
    render_heatmap_2d,
)


def _find_player_class_ids(model: YOLO) -> list[int]:
    """Identify class IDs corresponding to players or persons."""
    names = model.names or {}
    matched = [
        int(cid)
        for cid, name in names.items()
        if str(name).lower() in {"player", "players", "person", "people"}
    ]
    return matched if matched else list(names.keys())


def _extract_torso_hist(frame: np.ndarray, xyxy: np.ndarray) -> np.ndarray | None:
    """Extract normalized HSV histogram of a player's upper-body torso."""
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    bw, bh = x2 - x1, y2 - y1
    if bw < 10 or bh < 20:
        return None
    tx1 = max(0, x1 + int(bw * 0.2))
    tx2 = min(w_img, x2 - int(bw * 0.2))
    ty1 = max(0, y1 + int(bh * 0.15))
    ty2 = min(h_img, y1 + int(bh * 0.55))
    if tx2 <= tx1 or ty2 <= ty1:
        return None
    crop = frame[ty1:ty2, tx1:tx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


def _assign_half_court_slots(
    dets: list[tuple[float, np.ndarray, tuple[float, float], tuple[float, float], np.ndarray | None]],
    slots: tuple[int, ...],
    last_pos_2d: dict[int, tuple[float, float]],
    slot_hists: dict[int, np.ndarray],
) -> dict[int, tuple[float, np.ndarray, tuple[float, float], tuple[float, float], np.ndarray | None]]:
    """Assign up to N detections on one half-court using 2D distance + jersey color."""
    if not dets:
        return {}
    dets = sorted(dets, key=lambda d: d[0], reverse=True)[: len(slots)]
    if len(slots) == 1:
        return {slots[0]: dets[0]}

    s0, s1 = slots[0], slots[1]
    has0, has1 = s0 in last_pos_2d, s1 in last_pos_2d

    def _dist_m(d_item, slot_id: int) -> float:
        p = d_item[3]
        q = last_pos_2d[slot_id]
        return pixels_to_meters(math.hypot(p[0] - q[0], p[1] - q[1]))

    def _cost(d_item, slot_id: int) -> float:
        dist_cost = _dist_m(d_item, slot_id)
        d_hist = d_item[4]
        s_hist = slot_hists.get(slot_id)
        if d_hist is not None and s_hist is not None:
            color_diff = float(cv2.compareHist(d_hist, s_hist, cv2.HISTCMP_BHATTACHARYYA))
            return dist_cost + 3.5 * color_diff
        return dist_cost

    if not has0 and not has1:
        dets_lr = sorted(dets, key=lambda d: d[3][0])
        return {slots[i]: dets_lr[i] for i in range(len(dets_lr))}

    if len(dets) == 1:
        d0 = dets[0]
        if has0 and has1:
            chosen = s0 if _cost(d0, s0) <= _cost(d0, s1) else s1
            return {chosen: d0}
        if has0:
            chosen = s0 if _dist_m(d0, s0) <= 1.8 else s1
            return {chosen: d0}
        chosen = s1 if _dist_m(d0, s1) <= 1.8 else s0
        return {chosen: d0}

    # Two detections on the half-court: minimize combined distance + appearance cost
    d0, d1 = dets[0], dets[1]
    if has0 and has1:
        cost_direct = _cost(d0, s0) + _cost(d1, s1)
        cost_swap = _cost(d0, s1) + _cost(d1, s0)
        return {s0: d0, s1: d1} if cost_direct <= cost_swap else {s0: d1, s1: d0}
    if has0:
        return {s0: d0, s1: d1} if _cost(d0, s0) <= _cost(d1, s0) else {s0: d1, s1: d0}
    return {s1: d0, s0: d1} if _cost(d0, s1) <= _cost(d1, s1) else {s1: d1, s0: d0}


class _VideoWriterH264:
    """Write browser-playable H.264 MP4 via PyAV, with OpenCV fallback."""

    def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
        # Ensure even dimensions for yuv420p
        self.width = width - (width % 2)
        self.height = height - (height % 2)
        self.use_av = False
        self.container = None
        self.stream = None
        self.cv_writer = None

        try:
            self.container = av.open(str(path), mode="w")
            self.stream = self.container.add_stream("libx264", rate=max(1, int(round(fps))))
            self.stream.width = self.width
            self.stream.height = self.height
            self.stream.pix_fmt = "yuv420p"
            self.stream.options = {"preset": "veryfast", "crf": "23"}
            self.use_av = True
        except Exception:
            if self.container is not None:
                self.container.close()
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.cv_writer = cv2.VideoWriter(str(path), fourcc, fps, (self.width, self.height))

    def write(self, bgr_frame: np.ndarray) -> None:
        if bgr_frame.shape[1] != self.width or bgr_frame.shape[0] != self.height:
            bgr_frame = cv2.resize(bgr_frame, (self.width, self.height))

        if self.use_av:
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            av_frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in self.stream.encode(av_frame):
                self.container.mux(packet)
        elif self.cv_writer is not None:
            self.cv_writer.write(bgr_frame)

    def close(self) -> None:
        if self.use_av and self.container is not None:
            for packet in self.stream.encode():
                self.container.mux(packet)
            self.container.close()
        elif self.cv_writer is not None:
            self.cv_writer.release()


def process_video(
    video_path: str | Path,
    model_path: str | Path,
    court_corners: list[tuple[float, float]],
    output_dir: str | Path,
    calibration_mode: str = "full_court",
    match_mode: str = "singles",
    conf_threshold: float = 0.35,
    court_margin_m: float = 0.0,
    trail_length: int = 45,
    frame_stride: int = 1,
    max_frames: int = 0,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict:
    """Run player detection, tracking, 2D projection, and heatmap generation.

    Returns a dictionary with output file paths and per-player statistics.
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片：{video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    effective_fps = max(1.0, fps / max(1, frame_stride))
    target_frames = total_video_frames
    if max_frames > 0 and total_video_frames > 0:
        target_frames = min(total_video_frames, max_frames * frame_stride)

    model = YOLO(str(model_path))
    player_class_ids = _find_player_class_ids(model)

    homography = compute_homography(court_corners, preset_key=calibration_mode)
    base_court = draw_badminton_court_2d()
    court_h, court_w = base_court.shape[:2]

    # Scale 2D court panel to match original video height
    panel_w = int(round(court_w * (vid_h / float(court_h))))
    out_w = vid_w + panel_w
    out_h = vid_h

    stem = video_path.stem
    out_video_path = output_dir / f"{stem}_tracked.mp4"
    out_heatmap_path = output_dir / f"{stem}_heatmap.png"
    out_trails_path = output_dir / f"{stem}_trails.png"
    out_stats_path = output_dir / f"{stem}_stats.json"

    writer = _VideoWriterH264(out_video_path, out_w, out_h, effective_fps)

    # Tracking state
    trajectories_2d: dict[int, list[tuple[float, float]]] = defaultdict(list)
    full_trail_segments: dict[int, list[list[tuple[float, float]]]] = defaultdict(lambda: [[]])
    trajectories_video: dict[int, list[tuple[int, int]]] = defaultdict(list)
    all_points_2d: list[tuple[float, float]] = []
    player_distances_m: dict[int, float] = defaultdict(float)
    player_frames: dict[int, int] = defaultdict(int)
    last_pos_2d: dict[int, tuple[float, float]] = {}
    slot_hists: dict[int, np.ndarray] = {}

    court_poly_draw = np.array(court_corners, dtype=np.int32).reshape((-1, 1, 2))
    net_y_px = MARGIN_PX + (COURT_LENGTH_M / 2.0) * PIXELS_PER_METER
    half_court_only = calibration_mode in {"half_court_near", "half_court_service_box"}
    frame_idx = 0
    processed_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            if max_frames > 0 and processed_count >= max_frames:
                break
            if (frame_idx - 1) % max(1, frame_stride) != 0:
                continue

            processed_count += 1
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=conf_threshold,
                classes=player_class_ids,
                verbose=False,
            )[0]

            annotated = frame.copy()
            # Subtle court outline on original frame
            cv2.polylines(annotated, [court_poly_draw], isClosed=True, color=(0, 255, 180), thickness=2)

            current_2d: dict[int, tuple[float, float]] = {}
            boxes = results.boxes
            if boxes is not None and boxes.id is not None and len(boxes) > 0:
                xyxy_list = boxes.xyxy.cpu().numpy()
                id_list = boxes.id.int().cpu().tolist()
                far_dets = []
                near_dets = []
                candidates = {}

                for xyxy, track_id in zip(xyxy_list, id_list):
                    tid = int(track_id)
                    foot_vid = (float((xyxy[0] + xyxy[2]) / 2.0), float(xyxy[3]))
                    pt_2d = project_point(homography, foot_vid)
                    # Filter out detections outside the calibrated badminton court
                    if not is_2d_point_in_court(pt_2d, margin_m=court_margin_m, half_court_only=half_court_only):
                        continue

                    area = float((xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]))
                    torso_hist = _extract_torso_hist(frame, xyxy)
                    det_item = (area, xyxy, foot_vid, pt_2d, torso_hist)

                    if match_mode in {"singles", "doubles"}:
                        if pt_2d[1] < net_y_px:
                            far_dets.append(det_item)
                        else:
                            near_dets.append(det_item)
                    else:
                        if tid not in candidates or area > candidates[tid][0]:
                            candidates[tid] = det_item

                if match_mode == "singles":
                    candidates.update(_assign_half_court_slots(far_dets, (1,), last_pos_2d, slot_hists))
                    candidates.update(_assign_half_court_slots(near_dets, (2,), last_pos_2d, slot_hists))
                elif match_mode == "doubles":
                    candidates.update(_assign_half_court_slots(far_dets, (1, 2), last_pos_2d, slot_hists))
                    candidates.update(_assign_half_court_slots(near_dets, (3, 4), last_pos_2d, slot_hists))

                for tid, (_, xyxy, foot_vid, pt_2d, torso_hist) in candidates.items():
                    if torso_hist is not None:
                        if tid not in slot_hists:
                            slot_hists[tid] = torso_hist
                        else:
                            # Gently adapt appearance histogram
                            slot_hists[tid] = cv2.addWeighted(slot_hists[tid], 0.92, torso_hist, 0.08, 0)
                    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
                    color = get_player_color(tid)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        annotated,
                        f"Player {tid}",
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

                    # Break trail on sudden jump (> 1.8 m/frame, e.g. replay cut or outlier)
                    is_jump = False
                    if tid in last_pos_2d:
                        dx = pt_2d[0] - last_pos_2d[tid][0]
                        dy = pt_2d[1] - last_pos_2d[tid][1]
                        step_m = pixels_to_meters(math.hypot(dx, dy))
                        if step_m > 1.8:
                            is_jump = True
                        elif step_m >= 0.04:
                            player_distances_m[tid] += step_m
                    last_pos_2d[tid] = pt_2d

                    if is_jump:
                        trajectories_video[tid].clear()
                        trajectories_2d[tid].clear()
                        if full_trail_segments[tid][-1]:
                            full_trail_segments[tid].append([])

                    # Video trail
                    trajectories_video[tid].append((int(round(foot_vid[0])), int(round(foot_vid[1]))))
                    if len(trajectories_video[tid]) > trail_length:
                        trajectories_video[tid] = trajectories_video[tid][-trail_length:]
                    if len(trajectories_video[tid]) >= 2:
                        pts_arr = np.array(trajectories_video[tid], dtype=np.int32)
                        cv2.polylines(
                            annotated,
                            [pts_arr],
                            isClosed=False,
                            color=color,
                            thickness=3,
                            lineType=cv2.LINE_AA,
                        )
                    cv2.circle(
                        annotated,
                        (int(round(foot_vid[0])), int(round(foot_vid[1]))),
                        5,
                        color,
                        -1,
                    )

                    # 2D court trajectory
                    current_2d[tid] = pt_2d
                    trajectories_2d[tid].append(pt_2d)
                    if len(trajectories_2d[tid]) > trail_length:
                        trajectories_2d[tid] = trajectories_2d[tid][-trail_length:]
                    full_trail_segments[tid][-1].append(pt_2d)
                    all_points_2d.append(pt_2d)
                    player_frames[tid] += 1

            court_2d = render_2d_frame(base_court, trajectories_2d, current_2d)
            court_panel = cv2.resize(court_2d, (panel_w, vid_h))
            combined = np.hstack([annotated, court_panel])
            writer.write(combined)

            if progress_callback and target_frames > 0:
                progress_callback(min(frame_idx, target_frames), target_frames)
    finally:
        cap.release()
        writer.close()

    # Save final 2D heatmap and full-match trajectory overview
    heatmap_img = render_heatmap_2d(base_court, all_points_2d)
    cv2.imwrite(str(out_heatmap_path), heatmap_img)

    trails_img = base_court.copy()
    for tid, segments in full_trail_segments.items():
        color = get_player_color(tid)
        for seg in segments:
            if len(seg) >= 2:
                arr = np.array([(int(round(x)), int(round(y))) for x, y in seg], dtype=np.int32)
                cv2.polylines(trails_img, [arr], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)
    cv2.imwrite(str(out_trails_path), trails_img)

    # Filter out brief noise tracks (< 15 frames) only in unpinned free mode
    min_frames = 1 if match_mode in {"singles", "doubles"} else 15
    players_summary = [
        {
            "player_id": f"Player {tid}",
            "track_id": tid,
            "distance_m": round(player_distances_m[tid], 2),
            "frames_tracked": player_frames[tid],
        }
        for tid in sorted(player_frames.keys())
        if player_frames[tid] >= min_frames
    ]

    summary = {
        "video_name": video_path.name,
        "match_mode": match_mode,
        "processed_frames": processed_count,
        "effective_fps": round(effective_fps, 2),
        "total_players": len(players_summary),
        "total_distance_m": round(sum(p["distance_m"] for p in players_summary), 2),
        "players": players_summary,
        "tracked_video": str(out_video_path),
        "heatmap_image": str(out_heatmap_path),
        "trails_image": str(out_trails_path),
    }
    out_stats_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
