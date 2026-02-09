"""
Single entrypoint: run stylize pipeline, then postprocess (FPS/frame sync).
Use this so you don't run stylize and postprocess separately.
Designed to be callable from adobe-pipeline/pipeline.py later.

Usage:
  python run_stylize_and_postprocess.py <video_folder> [output_folder]

  video_folder   - folder containing source videos
  output_folder  - optional; default: <video_folder>/stylized_output

Example:
  python run_stylize_and_postprocess.py ./my_videos
  python run_stylize_and_postprocess.py ./my_videos ./out
"""

import sys
from pathlib import Path
from typing import List, Dict, Any

# Project root
_root = Path(__file__).resolve().parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from stylize import run_stylize
from postprocess import run_postprocess


def run_stylize_and_postprocess(
    video_folder: Path,
    output_folder: Path = None,
    openai_api_key: str = None,
    fal_api_key: str = None,
    single_video_path: Path = None,
) -> List[Dict[str, Any]]:
    """
    Run stylize on all videos in video_folder, then run postprocess to sync
    original and stylized videos (FPS, frame count) and write comparison report.

    Args:
        video_folder: folder with source videos
        output_folder: where stylized videos and Excel go; default video_folder / "stylized_output"
        openai_api_key: optional; otherwise uses OPENAI_API_KEY from env
        fal_api_key: optional; otherwise uses FAL_API_KEY from env
        single_video_path: optional; if set, only this video is processed (e.g. for runner one-video-per-ctx)

    Returns:
        List of dicts, one per video, with keys:
        style_name, prompt, model_used, total_cost, fps_matched, codec_matched,
        resolution_matched, number_of_frames_matched, source_video, target_video
    """
    video_folder = Path(video_folder)
    if output_folder is None:
        output_folder = video_folder / "stylized_output"
    output_folder = Path(output_folder)

    stylize_results = run_stylize(
        video_folder,
        output_folder,
        openai_api_key=openai_api_key,
        fal_api_key=fal_api_key,
        single_video_path=single_video_path,
    )
    if not stylize_results:
        print("No videos stylized; skipping postprocess.")
        return []

    report_path = output_folder / "comparison_report.xlsx"
    # When running one video (e.g. runner with many workers), only postprocess that file so we don't read other workers' in-progress files (avoids "moov atom not found" / "invalid mvhd").
    only_files = [s["target"] for s in stylize_results if s.get("target")] if single_video_path else None
    check_results = run_postprocess(video_folder, output_folder, report_path, only_stylized_basenames=only_files)

    # Index check results by stylized filename for merge
    check_by_stylized = {}
    for row in check_results or []:
        name = row.get("Stylized Video")
        if name is not None:
            check_by_stylized[name] = row

    merged = []
    for s in stylize_results:
        target_name = s.get("target") or ""
        ch = check_by_stylized.get(target_name) or {}
        fps_ok = (ch.get("FPS Match") or "") == "OK"
        codec_ok = (ch.get("Codec Match") or "") == "OK"
        res_ok = (ch.get("Resolution Match") or "") == "OK"
        frames_count = ch.get("Stylized Frames") or ch.get("OG Frames")
        try:
            number_frames = int(frames_count) if frames_count is not None else 0
        except (TypeError, ValueError):
            number_frames = 0
        merged.append({
            "style_name": s.get("style", ""),
            "prompt": s.get("prompt", ""),
            "model_used": s.get("model_used", ""),
            "total_cost": round(float(s.get("cost", 0)), 4),
            "fps_matched": fps_ok,
            "codec_matched": codec_ok,
            "resolution_matched": res_ok,
            "number_of_frames_matched": number_frames,
            "source_video": s.get("source", ""),
            "target_video": target_name,
        })
    return merged


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    video_folder = Path(sys.argv[1])
    output_folder = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    try:
        run_stylize_and_postprocess(video_folder, output_folder)
    except (ValueError, FileNotFoundError) as e:
        print(f"✗ {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
