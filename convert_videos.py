"""Batch convert iPhone HEVC (.MOV) videos in D:\\badminton to universal H.264 (.mp4)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SOURCE_DIR = Path(r"D:\badminton")
OUTPUT_DIR = SOURCE_DIR / "converted_mp4"


def convert_all(scale_1080p: bool = True) -> None:
    if not SOURCE_DIR.exists():
        print(f"找不到來源資料夾：{SOURCE_DIR}")
        return

    mov_files = sorted(
        p
        for p in SOURCE_DIR.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".mov", ".mp4"}
        and OUTPUT_DIR not in p.parents
    )

    if not mov_files:
        print("資料夾內沒有找到可轉換的 .MOV / .MP4 影片。")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mode_text = "1080p 通用 H.264 MP4" if scale_1080p else "原始解析度 H.264 MP4"
    print(f"共找到 {len(mov_files)} 支影片，準備轉換為「{mode_text}」")
    print(f"輸出位置：{OUTPUT_DIR}\n")

    for idx, src in enumerate(mov_files, start=1):
        rel = src.relative_to(SOURCE_DIR)
        dst = (OUTPUT_DIR / rel).with_suffix(".mp4")
        dst.parent.mkdir(parents=True, exist_ok=True)

        if dst.exists() and dst.stat().st_size > 0:
            print(f"[{idx}/{len(mov_files)}] 已存在，跳過：{rel}")
            continue

        print(f"[{idx}/{len(mov_files)}] 正在轉換：{rel} ...")
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "23",
        ]
        if scale_1080p:
            cmd.extend(["-vf", "scale='min(1920,iw)':-2"])
        cmd.extend(["-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(dst)])

        result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if result.returncode == 0:
            size_mb = dst.stat().st_size / (1024 * 1024)
            print(f"    -> 完成！輸出 {dst.name} ({size_mb:.1f} MB)")
        else:
            print(f"    -> 轉換失敗：{result.stderr[-300:]}")
            if dst.exists():
                dst.unlink()

    print("\n全部轉檔作業結束！")


def main() -> None:
    print("==========================================")
    print("  HEVC (.MOV) -> 通用 H.264 (.MP4) 轉換器")
    print("==========================================")
    print("1. 轉成 1080p 通用 MP4（推薦：速度快、電腦播放與 AI 分析最順）")
    print("2. 保留原始解析度 (4K) 轉 MP4（檔案較大、轉檔較久）")
    choice = input("\n請輸入 1 或 2（直接按 Enter 預設為 1）：").strip()
    scale_1080p = choice != "2"
    convert_all(scale_1080p=scale_1080p)


if __name__ == "__main__":
    main()
