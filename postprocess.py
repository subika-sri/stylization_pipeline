#!/usr/bin/env python3
"""
Video Tools - Sync Original and Stylized Videos (V2 with Frame Matching)
=========================================================================

This script synchronizes original and stylized videos by:
1. Converting stylized videos to match original FPS
2. Matching frame counts between source and stylized videos:
   - If difference is 1-2 frames: duplicate last frame(s) to match
   - If difference is larger: use uniform interpolation maintaining FPS
   - If source has more frames (positive diff): adjust stylized video
   - If stylized has more frames (negative diff): adjust source video
3. Checking all video properties and generating a report

Usage:
    python postprocess_v2.py <og_folder> <stylized_folder> [report_path]

Arguments:
    og_folder        - Path to folder containing original videos
    stylized_folder  - Path to folder containing stylized videos
    report_path      - (Optional) Path to save comparison report (default: comparison_report.xlsx)

Example:
    python postprocess_v2.py ./og_videos ./stylized_videos
    python postprocess_v2.py ./og_videos ./stylized_videos report.xlsx
"""

import sys
import cv2
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional, List

# Try to import pandas for Excel report (optional)
try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False


# =============================================================================
# COMMON UTILITIES
# =============================================================================

VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv', '.wmv']


def get_video_codec_info(video_path: Path) -> Dict[str, str]:
    """Extract video codec and container format using ffprobe."""
    result = {
        "video_codec": "unknown",
        "audio_codec": "unknown",
    }
    
    try:
        # Get video codec
        cmd_video = [
            'ffprobe', '-v', 'error',
            '-select_streams', 'v:0',
            '-show_entries', 'stream=codec_name',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            str(video_path)
        ]
        proc = subprocess.run(cmd_video, capture_output=True, text=True)
        if proc.returncode == 0 and proc.stdout.strip():
            result["video_codec"] = proc.stdout.strip()
        
        # Get audio codec
        cmd_audio = [
            'ffprobe', '-v', 'error',
            '-select_streams', 'a:0',
            '-show_entries', 'stream=codec_name',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            str(video_path)
        ]
        proc = subprocess.run(cmd_audio, capture_output=True, text=True)
        if proc.returncode == 0 and proc.stdout.strip():
            result["audio_codec"] = proc.stdout.strip()
        else:
            result["audio_codec"] = "none"
        
    except FileNotFoundError:
        print(f"[WARNING] ffprobe not found - codec detection skipped")
    except Exception as e:
        print(f"[WARNING] Error getting codec info: {e}")
    
    return result


def get_video_properties(video_path: Path, max_retries: int = 2, retry_delay: float = 1.5) -> Optional[Dict]:
    """Extract video properties (FPS, resolution, duration, frame count, codec, format).
    Retries up to max_retries times with retry_delay seconds between attempts (helps when
    file is still being written or briefly unreadable). Returns None if corrupt/incomplete.
    """
    import time
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                cap.release()
                if attempt < max_retries:
                    time.sleep(retry_delay)
                    continue
                return None

            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0

            # Sanity check: invalid mvhd can give garbage (e.g. negative or huge values)
            if fps <= 0 or width <= 0 or height <= 0 or total_frames < 0:
                cap.release()
                if attempt < max_retries:
                    time.sleep(retry_delay)
                    continue
                return None

            cap.release()

            # Get codec info
            codec_info = get_video_codec_info(video_path)

            return {
                "fps": fps,
                "width": width,
                "height": height,
                "resolution": f"{width}x{height}",
                "total_frames": total_frames,
                "duration": duration,
                "video_codec": codec_info["video_codec"],
                "audio_codec": codec_info["audio_codec"],
                "file_extension": video_path.suffix.lower()
            }
        except Exception as e:
            last_error = e
            if attempt < max_retries:
                time.sleep(retry_delay)
                continue
            print(f"Error reading {video_path.name}: {e}")
            return None
    return None


def find_video_files(folder: Path) -> List[Path]:
    """Find all video files in a folder."""
    video_files_set = set()
    for ext in VIDEO_EXTENSIONS:
        video_files_set.update(folder.glob(f"*{ext}"))
        video_files_set.update(folder.glob(f"*{ext.upper()}"))
    return sorted(video_files_set, key=lambda p: p.name)


def create_video_mapping(video_files: List[Path]) -> Dict[str, Path]:
    """Create a mapping of filenames to video paths."""
    mapping = {}
    for video in video_files:
        if video.name not in mapping:
            mapping[video.name] = video
    return mapping


def find_matching_og_video(stylized_name: str, og_videos: Dict[str, Path]) -> Optional[Path]:
    """Find matching OG video for a stylized video by filename."""
    # Try exact match first
    if stylized_name in og_videos:
        return og_videos[stylized_name]
    
    # Extract base name by removing _prompt{1,2,3}_stylized pattern
    base_name = re.sub(r'_prompt\d+_stylized', '', stylized_name)
    
    if base_name in og_videos:
        return og_videos[base_name]
    
    # Also try removing just _stylized suffix
    base_name2 = re.sub(r'_stylized', '', stylized_name)
    if base_name2 in og_videos:
        return og_videos[base_name2]
    
    # Try replacing TV with SV
    if '_TV_' in stylized_name:
        og_name = stylized_name.replace('_TV_', '_SV_')
        if og_name in og_videos:
            return og_videos[og_name]
    
    # Case-insensitive search
    base_name_lower = base_name.lower().replace('.mp4', '').replace('.avi', '').replace('.mov', '')
    for og_name, og_path in og_videos.items():
        og_stem_lower = og_path.stem.lower()
        if og_stem_lower == base_name_lower or base_name_lower in og_stem_lower:
            return og_path
    
    return None


def replace_file_with_temp(temp_path: Path, target_path: Path) -> bool:
    """Replace target file with temp file."""
    if temp_path.exists():
        try:
            if target_path.exists():
                target_path.unlink()
            temp_path.rename(target_path)
            return True
        except Exception as e:
            print(f"[ERROR] Error replacing file: {e}")
            if temp_path.exists():
                temp_path.unlink()
            return False
    else:
        print(f"[ERROR] Output file was not created")
        return False


# =============================================================================
# STEP 1: CONVERT STYLIZED VIDEOS TO OG RESOLUTION (when mismatch)
# =============================================================================

def convert_video_to_resolution(
    input_path: Path,
    output_path: Path,
    target_width: int,
    target_height: int,
) -> bool:
    """Resize video to target resolution. Writes to temp then replaces output_path. Original unchanged."""
    if not input_path.exists():
        print(f"[ERROR] Input video not found: {input_path}")
        return False
    tw = target_width + (target_width % 2)
    th = target_height + (target_height % 2)
    temp_output = output_path.parent / f"temp_res_{output_path.name}"
    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-vf", f"scale={tw}:{th}:flags=lanczos",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
        str(temp_output),
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[ERROR] FFmpeg resize failed: {r.stderr[:400]}")
            if temp_output.exists():
                temp_output.unlink()
            return False
        return replace_file_with_temp(temp_output, output_path)
    except FileNotFoundError:
        print("[ERROR] FFmpeg not found. Please install FFmpeg and add it to PATH.")
        return False
    except Exception as e:
        print(f"[ERROR] Error during resolution conversion: {e}")
        if temp_output.exists():
            temp_output.unlink()
        return False


def run_convert_resolution(og_folder: Path, stylized_folder: Path, only_stylized_basenames: Optional[List[str]] = None):
    """Convert stylized videos to OG resolution when they don't match. OG files are never modified."""
    og_videos = create_video_mapping(find_video_files(og_folder))
    stylized_videos = find_video_files(stylized_folder)
    if only_stylized_basenames is not None:
        stylized_videos = [p for p in stylized_videos if p.name in only_stylized_basenames]

    if not og_videos or not stylized_videos:
        print("[ERROR] No videos found")
        return

    print(f"\n{'='*70}")
    print("STEP 1/4: CONVERT STYLIZED VIDEOS TO OG RESOLUTION (when mismatch)")
    print(f"{'='*70}")
    print(f"[FOLDER] OG: {og_folder}")
    print(f"[FOLDER] Stylized: {stylized_folder}")
    print(f"[VIDEO] {len(og_videos)} OG, {len(stylized_videos)} stylized")
    print(f"{'='*70}\n")

    successful, failed, skipped, not_found = 0, 0, 0, 0

    for i, stylized_video in enumerate(stylized_videos, 1):
        print(f"[{i}/{len(stylized_videos)}] {stylized_video.name}")

        og_video = find_matching_og_video(stylized_video.name, og_videos)
        if not og_video:
            print("   [WARNING] No matching OG video")
            not_found += 1
            continue

        og_props = get_video_properties(og_video)
        stylized_props = get_video_properties(stylized_video)

        if not og_props or not stylized_props:
            print("   [ERROR] Could not read video properties")
            failed += 1
            continue

        og_res = og_props["resolution"]
        sty_res = stylized_props["resolution"]
        if og_res == sty_res:
            print(f"   [SKIP] Already at OG resolution {og_res}")
            skipped += 1
            continue

        print(f"   [CONVERTING] {sty_res} -> {og_res} (OG resolution)")

        if convert_video_to_resolution(
            stylized_video,
            stylized_video,
            og_props["width"],
            og_props["height"],
        ):
            print("   [OK] Converted to OG resolution")
            successful += 1
        else:
            print("   [ERROR] Failed")
            failed += 1

    print(f"\n[SUMMARY] OK:{successful} Failed:{failed} Skipped:{skipped} NotFound:{not_found}\n")


# =============================================================================
# STEP 2: CONVERT STYLIZED VIDEOS TO OG FPS
# =============================================================================

def convert_video_fps(input_path: Path, output_path: Path, target_fps: float) -> bool:
    """Convert video to target FPS using FFmpeg with H.264 codec."""
    if not input_path.exists():
        print(f"[ERROR] Input video not found: {input_path}")
        return False
    
    # Check current FPS
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f"[ERROR] Could not open input video: {input_path}")
        return False
    
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    
    if abs(original_fps - target_fps) < 0.01:
        return True  # Already at target FPS
    
    temp_output = output_path.parent / f"temp_{output_path.name}"
    
    # Use FFmpeg with H.264 codec for ad platform compatibility
    cmd = [
        'ffmpeg', '-y',  # Overwrite output
        '-i', str(input_path),
        '-r', str(target_fps),  # Output frame rate
        '-c:v', 'libx264',  # H.264 codec
        '-preset', 'medium',  # Encoding speed/quality tradeoff
        '-crf', '18',  # High quality (lower = better, 18-23 is good)
        '-c:a', 'aac',  # Audio codec
        '-b:a', '192k',  # Audio bitrate
        '-movflags', '+faststart',  # Web optimization
        str(temp_output)
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True
        )
        
        if result.returncode != 0:
            print(f"[ERROR] FFmpeg failed: {result.stderr}")
            if temp_output.exists():
                temp_output.unlink()
            return False
        
        return replace_file_with_temp(temp_output, output_path)
        
    except FileNotFoundError:
        print(f"[ERROR] FFmpeg not found. Please install FFmpeg and add it to PATH.")
        return False
    except Exception as e:
        print(f"[ERROR] Error during conversion: {e}")
        if temp_output.exists():
            temp_output.unlink()
        return False


def run_convert(og_folder: Path, stylized_folder: Path, only_stylized_basenames: Optional[List[str]] = None):
    """Convert stylized videos to match OG FPS. If only_stylized_basenames is set, only those files are processed."""
    og_videos = create_video_mapping(find_video_files(og_folder))
    stylized_videos = find_video_files(stylized_folder)
    if only_stylized_basenames is not None:
        stylized_videos = [p for p in stylized_videos if p.name in only_stylized_basenames]
    
    if not og_videos or not stylized_videos:
        print(f"[ERROR] No videos found")
        return
    
    print(f"\n{'='*70}")
    print("STEP 2/4: CONVERT STYLIZED VIDEOS TO OG FPS")
    print(f"{'='*70}")
    print(f"[FOLDER] OG: {og_folder}")
    print(f"[FOLDER] Stylized: {stylized_folder}")
    print(f"[VIDEO] {len(og_videos)} OG, {len(stylized_videos)} stylized")
    print(f"{'='*70}\n")
    
    successful, failed, skipped, not_found = 0, 0, 0, 0
    
    for i, stylized_video in enumerate(stylized_videos, 1):
        print(f"[{i}/{len(stylized_videos)}] {stylized_video.name}")
        
        og_video = find_matching_og_video(stylized_video.name, og_videos)
        if not og_video:
            print(f"   [WARNING] No matching OG video")
            not_found += 1
            continue
        
        og_props = get_video_properties(og_video)
        stylized_props = get_video_properties(stylized_video)
        
        if not og_props or not stylized_props:
            print(f"   [ERROR] Could not read video properties")
            failed += 1
            continue
        
        og_fps, stylized_fps = og_props['fps'], stylized_props['fps']
        
        if abs(stylized_fps - og_fps) < 0.01:
            print(f"   [SKIP] Already at {og_fps:.2f} FPS")
            skipped += 1
            continue
        
        print(f"   [CONVERTING] {stylized_fps:.2f} -> {og_fps:.2f} FPS")
        
        if convert_video_fps(stylized_video, stylized_video, og_fps):
            print(f"   [OK] Converted")
            successful += 1
        else:
            print(f"   [ERROR] Failed")
            failed += 1
    
    print(f"\n[SUMMARY] OK:{successful} Failed:{failed} Skipped:{skipped} NotFound:{not_found}\n")


# =============================================================================
# STEP 2: MATCH FRAME COUNTS
# =============================================================================

def add_frames_exact(input_path: Path, output_path: Path, target_frames: int) -> bool:
    """
    Add frames to reach exact target frame count.
    - For 1-2 frames: duplicates last frame
    - For 3+ frames: spreads duplications uniformly throughout video
    
    Always produces EXACT frame count.
    """
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        return False
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Read all frames
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    
    if not frames:
        return False
    
    current_frames = len(frames)
    frames_to_add = target_frames - current_frames
    
    if frames_to_add <= 0:
        return False
    
    temp_dir = tempfile.gettempdir()
    raw_temp = Path(temp_dir) / f"raw_add_{input_path.name}"
    temp_output = Path(temp_dir) / f"temp_add_{input_path.name}"
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(raw_temp), fourcc, fps, (width, height))
    
    if not out.isOpened():
        return False
    
    if frames_to_add <= 2:
        # Simple: duplicate last frame(s)
        for frame in frames:
            out.write(frame)
        last_frame = frames[-1]
        for _ in range(frames_to_add):
            out.write(last_frame)
    else:
        # Spread duplications uniformly throughout the video
        # Calculate which frames to duplicate (spread evenly)
        step = current_frames / (frames_to_add + 1)
        duplicate_at = set(int(step * (i + 1)) for i in range(frames_to_add))
        
        frames_written = 0
        for i, frame in enumerate(frames):
            out.write(frame)
            frames_written += 1
            # Duplicate this frame if it's a duplication point
            if i in duplicate_at:
                out.write(frame)
                frames_written += 1
        
        # If we're still short (due to rounding), add more at the end
        while frames_written < target_frames:
            out.write(frames[-1])
            frames_written += 1
    
    out.release()
    
    # Re-encode with FFmpeg H.264
    cmd = [
        'ffmpeg', '-y',
        '-i', str(raw_temp),
        '-c:v', 'libx264',
        '-preset', 'medium',
        '-crf', '18',
        '-an',  # No audio (source video likely has no audio)
        '-movflags', '+faststart',
        str(temp_output)
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if raw_temp.exists():
            raw_temp.unlink()
        
        if result.returncode != 0:
            print(f"[ERROR] FFmpeg failed: {result.stderr}")
            if temp_output.exists():
                temp_output.unlink()
            return False
        
        return replace_file_with_temp(temp_output, output_path)
        
    except Exception as e:
        print(f"[ERROR] {e}")
        if raw_temp.exists():
            raw_temp.unlink()
        if temp_output.exists():
            temp_output.unlink()
        return False


def match_frame_count(video_to_adjust: Path, frames_to_add: int) -> bool:
    """
    Add frames to video to match target frame count.
    Always ADDS frames - never removes.
    
    Args:
        video_to_adjust: Path to video that needs more frames
        frames_to_add: Number of frames to add
    
    Returns:
        True if successful, False otherwise
    """
    if frames_to_add <= 0:
        return True  # Nothing to add
    
    # Get current frame count
    props = get_video_properties(video_to_adjust)
    if not props:
        return False
    
    current_frames = props['total_frames']
    target_frames = current_frames + frames_to_add
    
    print(f"   [ADD] +{frames_to_add} frame(s): {current_frames} → {target_frames} frames")
    success = add_frames_exact(video_to_adjust, video_to_adjust, target_frames)
    
    if not success:
        return False
    
    # Verify the result
    props = get_video_properties(video_to_adjust)
    if props:
        actual_frames = props['total_frames']
        if actual_frames == target_frames:
            print(f"   [OK] Frame count: {actual_frames} (exact match)")
            return True
        else:
            print(f"   [WARNING] Frame count: {actual_frames}, expected: {target_frames} (diff: {actual_frames - target_frames})")
            return False
    else:
        print(f"   [WARNING] Could not verify frame count")
        return False


def run_frame_match(og_folder: Path, stylized_folder: Path, only_stylized_basenames: Optional[List[str]] = None):
    """
    Match frame counts between OG and stylized videos.
    Always ADDS frames to the shorter video to match the longer one.
    If only_stylized_basenames is set, only those files are processed.
    """
    og_videos = create_video_mapping(find_video_files(og_folder))
    stylized_videos = find_video_files(stylized_folder)
    if only_stylized_basenames is not None:
        stylized_videos = [p for p in stylized_videos if p.name in only_stylized_basenames]
    
    if not og_videos or not stylized_videos:
        print(f"[ERROR] No videos found")
        return
    
    print(f"\n{'='*70}")
    print("STEP 3/4: MATCH FRAME COUNTS (ADD FRAMES TO SHORTER VIDEO)")
    print(f"{'='*70}")
    print(f"[FOLDER] OG: {og_folder}")
    print(f"[FOLDER] Stylized: {stylized_folder}")
    print(f"[VIDEO] {len(og_videos)} OG, {len(stylized_videos)} stylized")
    print(f"{'='*70}\n")
    
    og_adjusted, stylized_adjusted, failed, skipped, not_found = 0, 0, 0, 0, 0
    
    for i, stylized_video in enumerate(stylized_videos, 1):
        print(f"[{i}/{len(stylized_videos)}] {stylized_video.name}")
        
        og_video = find_matching_og_video(stylized_video.name, og_videos)
        if not og_video:
            print(f"   [WARNING] No matching OG video")
            not_found += 1
            continue
        
        og_props = get_video_properties(og_video)
        stylized_props = get_video_properties(stylized_video)
        
        if not og_props or not stylized_props:
            print(f"   [ERROR] Could not read video properties")
            failed += 1
            continue
        
        og_frames = og_props['total_frames']
        stylized_frames = stylized_props['total_frames']
        
        # Calculate difference: OG_frames - stylized_frames
        diff = og_frames - stylized_frames
        
        if diff == 0:
            print(f"   [SKIP] Frames already match ({og_frames})")
            skipped += 1
            continue
        
        print(f"   OG: {og_frames} frames, Stylized: {stylized_frames} frames, Diff: {diff}")
        
        if diff > 0:
            # OG has MORE frames → STYLIZED is shorter → add frames to STYLIZED
            print(f"   [ADJUST STYLIZED] Stylized is shorter, adding {diff} frame(s)")
            if match_frame_count(stylized_video, diff):
                print(f"   [OK] Stylized video adjusted")
                stylized_adjusted += 1
            else:
                print(f"   [ERROR] Failed to adjust stylized video")
                failed += 1
        else:
            # Stylized has MORE frames → OG is shorter → add frames to OG
            frames_to_add = abs(diff)
            print(f"   [ADJUST OG] OG is shorter, adding {frames_to_add} frame(s)")
            if match_frame_count(og_video, frames_to_add):
                print(f"   [OK] OG video adjusted")
                og_adjusted += 1
            else:
                print(f"   [ERROR] Failed to adjust OG video")
                failed += 1
    
    print(f"\n[SUMMARY] OG Adjusted:{og_adjusted} Stylized Adjusted:{stylized_adjusted} Failed:{failed} Skipped:{skipped} NotFound:{not_found}\n")


# =============================================================================
# STEP 3: CHECK VIDEO PROPERTIES
# =============================================================================

def run_check(og_folder: Path, stylized_folder: Path, report_path: Path, only_stylized_basenames: Optional[List[str]] = None):
    """Check video properties and generate report. Returns list of per-video check dicts. If only_stylized_basenames is set, only those files are checked."""
    og_videos = create_video_mapping(find_video_files(og_folder))
    stylized_videos = find_video_files(stylized_folder)
    if only_stylized_basenames is not None:
        stylized_videos = [p for p in stylized_videos if p.name in only_stylized_basenames]
    
    if not og_videos or not stylized_videos:
        print(f"[ERROR] No videos found")
        return []
    
    print(f"\n{'='*70}")
    print("STEP 4/4: CHECK VIDEO PROPERTIES")
    print(f"{'='*70}")
    print(f"[FOLDER] OG: {og_folder}")
    print(f"[FOLDER] Stylized: {stylized_folder}")
    print(f"[VIDEO] {len(og_videos)} OG, {len(stylized_videos)} stylized")
    print(f"{'='*70}\n")
    
    results = []
    all_match, mismatches = 0, 0
    
    for stylized_video in stylized_videos:
        print(f"Checking: {stylized_video.name}")
        
        og_video = find_matching_og_video(stylized_video.name, og_videos)
        if not og_video:
            print(f"  [WARNING] No matching OG video")
            results.append({"Stylized Video": stylized_video.name, "Status": "OG not found"})
            continue
        
        og_props = get_video_properties(og_video)
        stylized_props = get_video_properties(stylized_video)
        
        if not og_props or not stylized_props:
            print(f"  [ERROR] Could not read video (file may be incomplete/corrupt – e.g. invalid mvhd; try re-running stylization for this file)")
            results.append({"Stylized Video": stylized_video.name, "Status": "Read error (incomplete/corrupt?)"})
            continue
        
        fps_match = abs(og_props['fps'] - stylized_props['fps']) < 0.01
        res_match = og_props['resolution'] == stylized_props['resolution']
        frame_match = og_props['total_frames'] == stylized_props['total_frames']
        codec_match = og_props['video_codec'] == stylized_props['video_codec']
        
        # Check if stylized video is H.264 (ideal for ad platforms)
        is_h264 = stylized_props['video_codec'].lower() in ['h264', 'avc', 'libx264']
        
        # Calculate frame difference
        frame_diff = og_props['total_frames'] - stylized_props['total_frames']
        
        status = "OK" if (fps_match and res_match and frame_match) else "MISMATCH"
        
        results.append({
            "Original Video": og_video.name,
            "Stylized Video": stylized_video.name,
            "OG FPS": f"{og_props['fps']:.2f}",
            "Stylized FPS": f"{stylized_props['fps']:.2f}",
            "FPS Match": "OK" if fps_match else "X",
            "OG Resolution": og_props['resolution'],
            "Stylized Resolution": stylized_props['resolution'],
            "Resolution Match": "OK" if res_match else "X",
            "OG Frames": og_props['total_frames'],
            "Stylized Frames": stylized_props['total_frames'],
            "Frame Diff (OG-Stylized)": frame_diff,
            "Frame Match": "OK" if frame_match else "X",
            "OG Duration (s)": f"{og_props['duration']:.2f}",
            "Stylized Duration (s)": f"{stylized_props['duration']:.2f}",
            "OG Video Codec": og_props['video_codec'],
            "Stylized Video Codec": stylized_props['video_codec'],
            "Codec Match": "OK" if codec_match else "X",
            "Is H.264": "YES" if is_h264 else "NO",
            "OG Audio Codec": og_props['audio_codec'],
            "Stylized Audio Codec": stylized_props['audio_codec'],
            "File Extension": stylized_props['file_extension'],
            "Status": status
        })
        
        print(f"  OG: {og_video.name}")
        print(f"  FPS: {og_props['fps']:.2f} -> {stylized_props['fps']:.2f} {'OK' if fps_match else 'X'}")
        print(f"  Resolution: {og_props['resolution']} -> {stylized_props['resolution']} {'OK' if res_match else 'X'}")
        print(f"  Frames: {og_props['total_frames']} -> {stylized_props['total_frames']} (diff: {frame_diff}) {'OK' if frame_match else 'X'}")
        print(f"  Video Codec: {og_props['video_codec']} -> {stylized_props['video_codec']} {'OK' if codec_match else 'X'} {'(H.264)' if is_h264 else ''}")
        
        if status == "OK":
            all_match += 1
        else:
            mismatches += 1
    
    # Save report
    if PANDAS_AVAILABLE and results:
        df = pd.DataFrame(results)
        df.to_excel(report_path, index=False)
        print(f"\n[REPORT] Saved to: {report_path}")
    elif not PANDAS_AVAILABLE:
        print(f"\n[WARNING] pandas not installed - no Excel report generated")
    
    print(f"\n[SUMMARY] All Match:{all_match} Mismatches:{mismatches}\n")
    return results


# =============================================================================
# MAIN - RUN ALL OPERATIONS
# =============================================================================

def run_postprocess(og_folder: Path, stylized_folder: Path, report_path: Path = None, only_stylized_basenames: Optional[List[str]] = None):
    """
    Run postprocess: convert FPS, match frames, write comparison report.
    Can be called from other scripts (e.g. combined stylize + postprocess runner).
    If only_stylized_basenames is set, only those stylized files are processed (use when running in parallel so we don't read other workers' in-progress files).
    Returns list of per-video check dicts (FPS Match, Codec Match, Resolution Match, Frame Match, etc.).
    """
    og_folder = Path(og_folder)
    stylized_folder = Path(stylized_folder)
    if report_path is None:
        report_path = stylized_folder / "comparison_report.xlsx"
    report_path = Path(report_path)

    if not og_folder.exists() or not og_folder.is_dir():
        raise FileNotFoundError(f"OG folder not found: {og_folder}")
    if not stylized_folder.exists() or not stylized_folder.is_dir():
        raise FileNotFoundError(f"Stylized folder not found: {stylized_folder}")

    print(f"\n{'#'*70}")
    print("# VIDEO SYNC - OG Resolution, FPS, Frame Match, Check Properties")
    print(f"{'#'*70}\n")
    run_convert_resolution(og_folder, stylized_folder, only_stylized_basenames=only_stylized_basenames)
    run_convert(og_folder, stylized_folder, only_stylized_basenames=only_stylized_basenames)
    run_frame_match(og_folder, stylized_folder, only_stylized_basenames=only_stylized_basenames)
    check_results = run_check(og_folder, stylized_folder, report_path, only_stylized_basenames=only_stylized_basenames)
    print(f"{'#'*70}")
    print("# SYNC COMPLETE")
    print(f"{'#'*70}\n")
    return check_results


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    
    og_folder = Path(sys.argv[1])
    stylized_folder = Path(sys.argv[2])
    report_path = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("comparison_report.xlsx")
    
    try:
        run_postprocess(og_folder, stylized_folder, report_path)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
