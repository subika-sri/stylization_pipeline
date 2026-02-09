#!/usr/bin/env python3
"""
Simple Video Stylization Script
================================

1. GPT analyzes the video and selects ONE style; creates the stylization instruction.
2. GPT stylizes the first frame: we send the first frame + GPT's instruction to an image
   stylization step (FAL style transfer), so GPT "directs" the style; no DALL-E.
3. Critic compares generated image vs original frame; detects any non-style changes.
4. Loop: refine instruction and regenerate until critic passes (style-only) or max iterations.
5. A single 2-4 line prompt (style + preservation, matching the finalized style image) is generated for Excel only; not sent to Kling.
6. Kling: only prompt = "convert @video to the style of @image", video_url, image_urls.

Usage:
    python stylize_simple.py <video_folder> [output_folder]

Environment:
    OPENAI_API_KEY  - for GPT analysis, critic, and refinement
    FAL_API_KEY     - for style transfer (stylize first frame) and Kling video
"""

import sys
import os
import time
import cv2
import base64
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from openai import OpenAI
from threading import Lock
import requests
import fal_client
import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================

STYLE_TAXONOMY = [
    "low_poly", "voxel_art", "claymation_look", "toon_shaded", "cel_shaded", "flat_vector",
    "gradient_vector", "vector", "acrylic_painting", "gouache_painting", "tempera_painting",
    "ink_wash", "sumi_e", "charcoal_drawing", "soft_pastel", "oil_pastel", "chalk_pastel",
    "conte_crayon", "pen_and_ink", "brush_and_ink", "impasto", "alla_prima", "plein_air",
    "fresco", "encaustic", "woodcut", "mezzotint", "lithograph", "cyanotype", "gesture_drawing",
    "architectural_sketch", "technical_drawing", "schematic_diagram", "comic_inks",
    "inked_line_art", "monoline_drawing", "brush_pen_sketch", "scribble_sketch", "doodle_notes",
    "notebook_sketch", "whiteboard_sketch", "chisel_marker_sketch", "cel_shading", "manga",
    "webtoon_style", "graphic_novel", "chibi", "disney_style", "studio_ghibli",
    "saturday_morning_cartoon", "anime_shonen", "anime_shojo", "cartoon_modern", "synthwave",
    "retrowave", "vaporwave", "bauhaus_poster", "surreal_collage", "weirdcore", "dark_fantasy",
    "grimdark", "fairy_tale_illustration", "cosmic_horror", "eldritch_horror", "glyph_icons",
    "duotone_graphic", "tritone_graphic", "letterpress_print", "gradient_mesh",
    "holographic_foil", "posterized_graphic", "geometric_abstraction", "op_art", "rococo",
    "impressionism", "post_impressionism", "fauvism", "cubism", "suprematism", "de_stijl",
    "bauhaus", "art_nouveau", "art_deco", "abstract_expressionism", "color_field_painting",
    "minimalism_art", "psychedelic_60s", "contemporary_minimal", "naive_art", "outsider_art",
    "folk_art", "ukiyo_e_woodblock", "japanese_woodblock", "chinese_ink_painting",
    "korean_minhwa", "persian_miniature", "mughal_miniature", "madhubani_painting",
    "warli_painting", "gond_art", "kalighat_painting", "azulejo_tiles", "greek_fresco",
    "african_wax_print", "canvas_texture", "watercolor_paper", "newsprint_texture", "vellum",
    "parchment", "stone_texture", "concrete_texture", "glitter_texture", "patina",
    "film_burn_overlay", "pinstripes", "gingham"
]

MODEL_ID = "fal-ai/kling-video/o1/video-to-video/edit"
# MODEL_ID = "fal-ai/kling-video/o3/pro/video-to-video/reference"
KLING_MAX_DURATION = 10.0
MAX_CRITIC_ITERATIONS = 5  # Loop until style-only or this many attempts

# FAL/Kling video dimension and frame-rate limits (from docs)
KLING_MAX_WIDTH = 2160
KLING_MIN_HEIGHT = 720
KLING_MIN_FPS = 24.0
KLING_MAX_FPS = 60.0
KLING_COST_PER_SECOND = 0.168  # For Excel cost column
STYLE_IMAGE_COST = 0.04  # Per style image (FAL style transfer)

print_lock = Lock()

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ============================================================================
# VIDEO ANALYSIS (ONE STYLE + STYLE IMAGE PROMPT)
# ============================================================================

def get_system_prompt() -> str:
    """System prompt: describe video, select one style, output a prompt that preserves structure."""
    styles_list = ", ".join(STYLE_TAXONOMY)
    return f"""You are an expert video stylization assistant.

You will see the first frame(s) of a video. Your task:

1. **Describe** the video content briefly (scene, subjects, mood, colors).

2. **Select ONE style** from this list that fits the video best: {styles_list}

3. **Output a single "Style Image Prompt"** (one paragraph) for generating a stylized image of this frame.

**CRITICAL - Structure preservation:** The image model will be instructed to change ONLY the artistic style. Your prompt must:
- Describe the EXACT same scene: same composition, same objects, same people, same clothing, same poses, same layout.
- Only add style instructions: e.g. brushwork, color palette, texture, line quality, medium (oil, watercolor, etc.).
- Do NOT suggest any change to structure, dress, face, body, objects, or arrangement. The output must be the same "photo" in a different art style, not a reinterpretation.

Format your response EXACTLY as follows:

**Description:**
[Brief description of the video]

**Selected Style:**
[One style name from the list]

**Style Image Prompt:**
[One paragraph: describe the scene exactly as in the frame, then add "in the style of [selected style]" and brief style-only details (e.g. brushwork, palette). Same structure, same everything — only style changes.]"""


def extract_first_frames(video_path: Path, max_frames: int = 5) -> tuple:
    """Extract the first N frames for analysis. Returns (frames_base64_list, frame_positions_list)."""
    with print_lock:
        print(f"📹 Extracting first frames from: {video_path.name}")
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_base64 = []
    frame_positions = []
    indices = list(range(0, min(max_frames, total_frames)))
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            h, w = frame.shape[:2]
            max_dim = 1024
            if h > max_dim or w > max_dim:
                scale = max_dim / max(h, w)
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frames_base64.append(base64.b64encode(buf).decode('utf-8'))
            frame_positions.append(idx)
    cap.release()
    if not frames_base64:
        raise ValueError(f"Could not extract frames from: {video_path}")
    with print_lock:
        print(f"✓ Extracted {len(frames_base64)} frame(s)")
    return frames_base64, frame_positions


def analyze_video(video_path: Path, api_key: str = None) -> str:
    """Analyze video with GPT: get description, one style, and style image prompt."""
    client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
    if not client.api_key:
        raise ValueError("OPENAI_API_KEY not set")
    frames_base64, frame_positions = extract_first_frames(video_path, max_frames=5)
    system_prompt = get_system_prompt()
    content = [{"type": "input_text", "text": system_prompt}]
    for i, frame_b64 in enumerate(frames_base64):
        content.append({"type": "input_text", "text": f"[Frame {i+1}]"})
        content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{frame_b64}"})
    with print_lock:
        print("📸 Analyzing with GPT...")
    response = client.responses.create(
        model="gpt-4.1-mini",
        input=[{"role": "user", "content": content}],
    )
    return response.output_text


def parse_analysis(response_text: str) -> dict:
    """Parse GPT response into description, style, and style_image_prompt."""
    result = {"description": "", "style": "", "style_image_prompt": ""}
    desc_match = re.search(r'\*\*Description:\*\*\s*(.*?)(?=\*\*Selected Style|$)', response_text, re.DOTALL)
    if desc_match:
        result["description"] = desc_match.group(1).strip()
    style_match = re.search(r'\*\*Selected Style:\*\*\s*(.*?)(?=\*\*Style Image Prompt|$)', response_text, re.DOTALL)
    if style_match:
        result["style"] = style_match.group(1).strip()
    prompt_match = re.search(r'\*\*Style Image Prompt:\*\*\s*(.*?)$', response_text, re.DOTALL)
    if prompt_match:
        result["style_image_prompt"] = prompt_match.group(1).strip()
    return result


# ============================================================================
# STYLE IMAGE: GPT DIRECTS STYLIZATION (FAL STYLE TRANSFER, NO DALL-E)
# ============================================================================

# FAL style transfer: apply artistic style from prompt to the given image.
FAL_STYLE_TRANSFER_ID = "fal-ai/image-editing/style-transfer"

# Instruction added to the style prompt so the model preserves structure.
STRUCTURE_INSTRUCTION = (
    "Change ONLY the artistic style (colors, brushwork, texture). "
    "Keep the exact same structure, composition, poses, clothing, objects, and layout. "
)

def generate_style_image(
    first_frame_path: Path,
    style_prompt: str,
    fal_key: str,
    output_path: Path,
) -> Path:
    """
    Stylize the first frame using GPT's instruction: upload frame to FAL and run
    style transfer with the given prompt (from GPT). No DALL-E.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with print_lock:
        print("🖼️ Stylizing first frame with GPT-directed style transfer (FAL)...")
    image_url = upload_file(first_frame_path, fal_key)
    full_prompt = STRUCTURE_INSTRUCTION + " " + (style_prompt[:1000] or "artistic style")
    result = fal_client.subscribe(
        FAL_STYLE_TRANSFER_ID,
        arguments={
            "image_url": image_url,
            "prompt": full_prompt,
            "output_format": "png",
        },
    )
    images = result.get("images") if isinstance(result, dict) else None
    if not images or not isinstance(images, list):
        raise ValueError("No images in style transfer result")
    url = images[0].get("url") if isinstance(images[0], dict) else images[0]
    if not url:
        raise ValueError("No image URL in style transfer result")
    r = requests.get(url, stream=True)
    r.raise_for_status()
    with open(output_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
    with print_lock:
        print(f"✓ Style image saved to {output_path.name}")
    return output_path


# ============================================================================
# CRITIC: COMPARE GENERATED VS ORIGINAL (NON-STYLE CHANGES)
# ============================================================================

CRITIC_SYSTEM = """You are a strict visual critic. You compare two images: ORIGINAL (first frame of a video) and GENERATED (stylized version).

Your job: decide if the generated image changed ONLY the style, or if it changed structure/content.

**Allowed (style only):** Different colors, brushwork, texture, shading, line style, artistic medium. Same composition, same objects, same people, same clothing, same poses, same layout.

**Not allowed (non-style):** Any change to structure, pose, clothing, objects, faces, body proportions, layout, added/removed elements, different arrangement.

Reply with EXACTLY one of these two formats:

If ONLY style changed:
**PASS: Style only**

If there are any non-style changes:
**FAIL:**
- [bullet list of non-style changes, e.g. "clothing detail changed", "pose different", "object missing"]"""


def critic_compare(
    original_frame_base64: str,
    generated_image_path: Path,
    api_key: str,
) -> tuple:
    """
    Compare original frame vs generated image. Returns (passed: bool, feedback: str).
    passed=True means only style changed; passed=False means non-style changes detected.
    """
    client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
    if not generated_image_path.exists():
        return False, "Generated image file missing"
    with open(generated_image_path, "rb") as f:
        gen_b64 = base64.b64encode(f.read()).decode("utf-8")
    content = [
        {"type": "input_text", "text": CRITIC_SYSTEM},
        {"type": "input_text", "text": "[ORIGINAL FRAME]"},
        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{original_frame_base64}"},
        {"type": "input_text", "text": "[GENERATED STYLIZED IMAGE]"},
        {"type": "input_image", "image_url": f"data:image/png;base64,{gen_b64}"},
    ]
    with print_lock:
        print("🔍 Critic: comparing generated image with original frame...")
    response = client.responses.create(
        model="gpt-4.1-mini",
        input=[{"role": "user", "content": content}],
    )
    text = (response.output_text or "").strip()
    passed = "**PASS: Style only**" in text or "**PASS: style only**" in text
    return passed, text


def get_refined_style_prompt(
    original_analysis: dict,
    critic_feedback: str,
    api_key: str,
) -> str:
    """Ask GPT for a revised style image prompt that fixes the critic's non-style complaints."""
    client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
    prompt = f"""The following style image prompt was used to generate a stylized frame. A critic compared the generated image with the original and reported NON-STYLE changes (structure/content changed when it should not).

**Current style:** {original_analysis.get('style', '')}
**Current Style Image Prompt:**
{original_analysis.get('style_image_prompt', '')}

**Critic feedback (non-style changes to fix):**
{critic_feedback}

Provide a REVISED "Style Image Prompt" (one paragraph) that:
1. Keeps the exact same artistic style.
2. Explicitly reinforces: same structure, same composition, same poses, same clothing, same objects, same layout — so the image model does not change anything except style.
3. Does not introduce new elements or alter the scene.

Reply with ONLY the revised paragraph, no other text. No ** markers."""

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}],
    )
    revised = (response.choices[0].message.content or "").strip()
    return revised if revised else original_analysis.get("style_image_prompt", "")


def generate_prompt_for_excel(
    analysis: dict,
    final_style_image_prompt: str,
    api_key: str,
) -> str:
    """
    Generate a single 2-4 line prompt for Excel (video style + preservation, documentation only).
    This prompt is NOT sent to Kling. It must describe the same style as the finalized style image.
    """
    client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
    style = analysis.get("style", "").strip()
    user = f"""You are writing a short video stylization prompt for documentation only (it will NOT be sent to the model).

The finalized style image was created using this style prompt:
---
{final_style_image_prompt[:600]}
---

Selected style name: {style}

Output ONE prompt in exactly 2-4 lines that:
1. Describes the same style as above (for the video): style name and how it looks (e.g. brushwork, palette).
2. States that only style changes; objects, structure, and content are preserved.

The text prompt and the finalized style image must refer to the same style. Output ONLY the 2-4 line prompt, no labels or quotes."""

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": user}],
    )
    prompt = (response.choices[0].message.content or "").strip()
    # Keep to 2-4 lines
    lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()][:4]
    return "\n".join(lines) if lines else f"Convert video to {style} style. Preserve all content and structure."


def get_video_duration_seconds(video_path: Path) -> float:
    """Return duration in seconds using ffprobe (or cv2 fallback)."""
    try:
        r = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0 and r.stdout.strip():
            return float(r.stdout.strip())
    except Exception:
        pass
    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        fps = cap.get(cv2.CAP_PROP_FPS) or 1
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        return n / fps if fps > 0 else 0.0
    return 0.0


# ============================================================================
# UPLOAD & KLING
# ============================================================================
# File uploads go to v3.fal.media/files/upload (FAL CDN). The 408 Request Timeout
# is from this upload step, not from the Queue API (queue.fal.run). Inference
# (style-transfer, Kling) already uses the queue via fal_client.subscribe.
#
# Async: fal_client.upload_file_async() works when you run inside an asyncio
# event loop—e.g. an async app or async batch runner. Use it to overlap uploads
# (e.g. style image + video in parallel) or to avoid blocking the loop. This
# script is synchronous, so we use SyncClient and upload_file().

# Timeout in seconds for FAL file uploads (videos can be large; 408 = Request Timeout)
FAL_UPLOAD_TIMEOUT = float(os.environ.get("FAL_UPLOAD_TIMEOUT", "900"))
FAL_UPLOAD_MAX_RETRIES = int(os.environ.get("FAL_UPLOAD_MAX_RETRIES", "5"))
FAL_UPLOAD_RETRY_DELAY = float(os.environ.get("FAL_UPLOAD_RETRY_DELAY", "20"))
# Compress images larger than this (bytes) before upload to reduce 408 risk
FAL_UPLOAD_COMPRESS_IMAGE_OVER_BYTES = int(os.environ.get("FAL_UPLOAD_COMPRESS_IMAGE_OVER_BYTES", "1048576"))  # 1 MiB


def _compress_image_for_upload(image_path: Path, temp_dir: Path, max_size_bytes: int) -> Path:
    """If image is larger than max_size_bytes, save a compressed JPEG (max side 1024) to temp_dir and return that path; else return original."""
    try:
        if image_path.stat().st_size <= max_size_bytes:
            return image_path
        img = cv2.imread(str(image_path))
        if img is None:
            return image_path
        h, w = img.shape[:2]
        max_side = 1024
        if h <= max_side and w <= max_side:
            # Resize not needed; save as JPEG to reduce size
            out_path = temp_dir / f"{image_path.stem}_upload.jpg"
            cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return out_path
        scale = max_side / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        out_path = temp_dir / f"{image_path.stem}_upload.jpg"
        cv2.imwrite(str(out_path), resized, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return out_path
    except Exception:
        return image_path


def _is_retryable_upload_error(e: Exception) -> bool:
    """True if this error is worth retrying (408, timeout, or other transient)."""
    err_str = str(e).lower()
    if "408" in err_str or "timeout" in err_str or "timed out" in err_str:
        return True
    # httpx/fal_client may expose status on response
    resp = getattr(e, "response", None)
    if resp is not None and getattr(resp, "status_code", None) == 408:
        return True
    # Retry on other likely-transient errors (5xx, connection errors)
    if resp is not None:
        sc = getattr(resp, "status_code", None)
        if sc is not None and 500 <= sc < 600:
            return True
    if "connection" in err_str or "network" in err_str or "unavailable" in err_str:
        return True
    return False


def upload_file(file_path: Path, api_key: str) -> str:
    """Upload file (video or image) to FAL file storage; return URL for use in requests.
    Uses fal_client (SyncClient with default_timeout) for large uploads; retries on 408/timeout."""
    os.environ["FAL_KEY"] = api_key
    client = fal_client.SyncClient(key=api_key, default_timeout=FAL_UPLOAD_TIMEOUT)
    last_error = None
    for attempt in range(1, FAL_UPLOAD_MAX_RETRIES + 1):
        with print_lock:
            print(f"📤 Uploading {file_path.name}... (attempt {attempt}/{FAL_UPLOAD_MAX_RETRIES})")
        try:
            url = client.upload_file(file_path)
            with print_lock:
                print(f"✓ Uploaded: {url[:60]}...")
            return url
        except Exception as e:
            last_error = e
            retryable = _is_retryable_upload_error(e)
            if attempt < FAL_UPLOAD_MAX_RETRIES and retryable:
                # Exponential backoff: 20s, 40s, 80s, 160s, ...
                delay = FAL_UPLOAD_RETRY_DELAY * (2 ** (attempt - 1))
                with print_lock:
                    msg = str(e).replace("\n", " ")[:80]
                    print(f"   ⚠ Upload failed ({msg}...), retrying in {delay:.0f}s...")
                time.sleep(delay)
            else:
                raise
    raise last_error


def generate_video(video_url: str, image_urls: list, prompt: str, api_key: str) -> dict:
    """Call Kling with prompt, video_url, and image_urls."""
    with print_lock:
        print("🎬 Generating video with Kling...")
    os.environ["FAL_KEY"] = api_key
    if len(prompt) > 1500:
        prompt = prompt[:1500]
        with print_lock:
            print("⚠️ Prompt truncated to 1500 chars")

    def on_queue_update(update):
        if isinstance(update, fal_client.InProgress):
            for log in update.logs:
                with print_lock:
                    print(f"   {log['message']}")

    result = fal_client.subscribe(
        MODEL_ID,
        arguments={
            "prompt": prompt,
            "video_url": video_url,
            "image_urls": image_urls,
        },
        with_logs=True,
        on_queue_update=on_queue_update,
    )
    return result


def extract_video_url(result: dict) -> str:
    if not result or not isinstance(result, dict):
        return None
    if "video" in result and isinstance(result["video"], dict):
        return result["video"].get("url")
    return result.get("url")


def download_video(url: str, output_path: Path):
    """Download video to a temp file then rename to output_path so the file only appears when complete (avoids readers seeing partial/invalid moov)."""
    with print_lock:
        print("📥 Downloading output...")
    r = requests.get(url, stream=True)
    r.raise_for_status()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(suffix=".mp4", dir=output_path.parent, prefix=".tmp_")
    try:
        with os.fdopen(fd, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        os.replace(temp_path, output_path)
        with print_lock:
            print(f"✓ Saved to {output_path.name}")
    except Exception:
        if os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except Exception:
                pass
        raise


def trim_video_to_duration(video_path: Path, max_duration: float, temp_dir: Path) -> Path:
    """Trim video to max_duration; save to temp file and return path. Original unchanged."""
    import subprocess
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return video_path
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps if fps > 0 else 0
    cap.release()
    if duration <= max_duration:
        return video_path
    out_path = temp_dir / f"trimmed_{video_path.name}"
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-t", str(max_duration),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
        str(out_path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise ValueError(f"FFmpeg failed: {r.stderr}")
    with print_lock:
        print(f"✓ Trimmed to {max_duration}s")
    return out_path


def resize_video_to_kling_limits(
    video_path: Path,
    temp_dir: Path,
    max_width: int = KLING_MAX_WIDTH,
    min_height: int = KLING_MIN_HEIGHT,
) -> Path:
    """
    Resize video to fit FAL/Kling limits: width <= max_width (2160), height >= min_height (720).
    Uses a single scale so we never exceed max width; height meets min when aspect ratio allows.
    Returns path to resized video (in temp_dir) or original path if no resize needed.
    """
    import subprocess
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return video_path
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    # Scale so that width <= max_width and height >= min_height when possible.
    # Use the most restrictive scale so we never exceed max_width.
    scale_w = max_width / width if width > max_width else 1.0
    scale_h = min_height / height if height < min_height else 1.0
    scale = min(scale_w, scale_h)
    if scale >= 0.999:
        return video_path

    new_w = int(round(width * scale))
    new_h = int(round(height * scale))
    new_w = min(new_w, max_width)
    new_h = max(new_h, min_height)
    new_w = new_w + (new_w % 2)
    new_h = new_h + (new_h % 2)

    with print_lock:
        print(f"📐 Resizing video {width}x{height} → {new_w}x{new_h} (Kling: max width {max_width}, min height {min_height})")
    out_path = temp_dir / f"resized_{video_path.name}"
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vf", f"scale={new_w}:{new_h}:flags=lanczos",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
        str(out_path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise ValueError(f"FFmpeg resize failed: {r.stderr}")
    with print_lock:
        print("✓ Resized for Kling")
    return out_path


def normalize_video_fps_for_kling(
    video_path: Path,
    temp_dir: Path,
    min_fps: float = KLING_MIN_FPS,
    max_fps: float = KLING_MAX_FPS,
) -> Path:
    """
    Re-encode video so FPS is within [min_fps, max_fps] (Kling allows 24–60 fps).
    If fps < min_fps, convert to min_fps; if fps > max_fps, convert to max_fps.
    Returns path to normalized video (in temp_dir) or original path if already in range.
    """
    import subprocess
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return video_path
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    cap.release()
    if fps <= 0:
        return video_path
    target_fps = None
    if fps < min_fps:
        target_fps = min_fps
    elif fps > max_fps:
        target_fps = max_fps
    if target_fps is None:
        return video_path

    with print_lock:
        print(f"🔄 Converting FPS {fps:.2f} → {target_fps} (Kling requires {min_fps}–{max_fps} fps)")
    out_path = temp_dir / f"fps_{target_fps}_{video_path.name}"
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-filter:v", f"fps={target_fps}",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
        str(out_path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise ValueError(f"FFmpeg fps conversion failed: {r.stderr}")
    with print_lock:
        print(f"✓ FPS normalized to {target_fps}")
    return out_path


# ============================================================================
# SINGLE-VIDEO PIPELINE
# ============================================================================

def process_one_video(
    video_path: Path,
    output_dir: Path,
    openai_key: str,
    fal_key: str,
) -> Optional[dict]:
    """
    Analyze -> style image + critic -> GPT prompt for Excel -> Kling (only "convert @video to the style of @image").
    Returns a dict for Excel (source, target, prompt, style, cost, ...) on success, None on skip/failure.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    out_video_path = output_dir / f"{video_path.stem}_stylized.mp4"
    temp_dir = Path(tempfile.gettempdir()) / "stylize_simple"
    temp_dir.mkdir(parents=True, exist_ok=True)
    style_image_path = temp_dir / f"{video_path.stem}_style_ref.png"
    to_cleanup = []

    # Skip if already stylized
    if out_video_path.exists():
        with print_lock:
            print(f"⏭️  Already stylized: {out_video_path.name} — skipping")
        return None  # No Excel row for skipped (no prompt/style from this run)

    try:
        # 1. Get first frame (for critic and for stylization) and analyze video
        frames_base64, _ = extract_first_frames(video_path, max_frames=5)
        original_first_frame_b64 = frames_base64[0]
        first_frame_path = temp_dir / f"{video_path.stem}_first_frame.jpg"
        first_frame_path.parent.mkdir(parents=True, exist_ok=True)
        with open(first_frame_path, "wb") as f:
            f.write(base64.b64decode(original_first_frame_b64))
        to_cleanup.append(first_frame_path)

        analysis_text = analyze_video(video_path, openai_key)
        analysis = parse_analysis(analysis_text)
        if not analysis["style_image_prompt"]:
            with print_lock:
                print("✗ No style image prompt in analysis")
            return None
        with print_lock:
            print(f"   Style: {analysis['style']}")

        # 2. Loop: GPT-directed style transfer on first frame -> critic -> refine until PASS or max iterations
        current_prompt = analysis["style_image_prompt"]
        style_image_count = 0
        for attempt in range(1, MAX_CRITIC_ITERATIONS + 1):
            with print_lock:
                print(f"   Attempt {attempt}/{MAX_CRITIC_ITERATIONS} (style image + critic)...")
            generate_style_image(first_frame_path, current_prompt, fal_key, style_image_path)
            style_image_count += 1

            passed, feedback = critic_compare(original_first_frame_b64, style_image_path, openai_key)
            with print_lock:
                if passed:
                    print("   ✓ Critic: PASS — style only, no structure/content changes")
                    break
                print("   ✗ Critic: FAIL — non-style changes detected:")
                for line in feedback.split("\n"):
                    if line.strip():
                        print(f"      {line.strip()}")

            if attempt < MAX_CRITIC_ITERATIONS:
                current_prompt = get_refined_style_prompt(analysis, feedback, openai_key)
                if not current_prompt:
                    current_prompt = analysis["style_image_prompt"]
                with print_lock:
                    print("   Refining prompt and retrying...")
        else:
            with print_lock:
                print("   Using best style image after max iterations.")

        # 3. Generate one 2-4 line prompt for Excel (video style + preservation; same style as finalized style image). Not sent to Kling.
        with print_lock:
            print("   📝 Generating 2-4 line prompt for Excel...")
        prompt_for_excel = generate_prompt_for_excel(analysis, current_prompt, openai_key)

        # 4. Trim, resize, normalize FPS to Kling limits (24–60 fps), then upload
        # Compress style image if large to reduce upload size and 408 risk
        style_upload_path = _compress_image_for_upload(
            style_image_path, temp_dir, FAL_UPLOAD_COMPRESS_IMAGE_OVER_BYTES
        )
        if style_upload_path != style_image_path:
            to_cleanup.append(style_upload_path)
        style_image_url = upload_file(style_upload_path, fal_key)
        video_to_use = trim_video_to_duration(video_path, KLING_MAX_DURATION, temp_dir)
        if video_to_use != video_path:
            to_cleanup.append(video_to_use)
        video_to_use = resize_video_to_kling_limits(video_to_use, temp_dir)
        if video_to_use != video_path and video_to_use not in to_cleanup:
            to_cleanup.append(video_to_use)
        video_to_use = normalize_video_fps_for_kling(video_to_use, temp_dir)
        if video_to_use != video_path and video_to_use not in to_cleanup:
            to_cleanup.append(video_to_use)
        duration_seconds = get_video_duration_seconds(video_to_use)
        video_url = upload_file(video_to_use, fal_key)

        # 5. Kling: only "convert @video to the style of @image" is sent
        kling_prompt = "convert @video to the style of @image"
        result = generate_video(
            video_url=video_url,
            image_urls=[style_image_url],
            prompt=kling_prompt,
            api_key=fal_key,
        )
        out_url = extract_video_url(result)
        if not out_url:
            with print_lock:
                print("✗ No video URL in Kling result")
            return None
        download_video(out_url, out_video_path)
        to_cleanup.append(style_image_path)  # Clean up temp style image now that we're done

        cost_kling = round(duration_seconds * KLING_COST_PER_SECOND, 4)
        cost_image = round(style_image_count * STYLE_IMAGE_COST, 4)
        cost = round(cost_kling + cost_image, 4)
        return {
            "source": video_path.name,
            "source_path": str(video_path),
            "target": out_video_path.name,
            "target_path": str(out_video_path),
            "prompt": prompt_for_excel,
            "style": analysis.get("style", ""),
            "model_used": "Kling",
            "duration_seconds": round(duration_seconds, 2),
            "cost_kling": cost_kling,
            "cost_style_image": cost_image,
            "style_image_count": style_image_count,
            "cost": cost,
        }
    except Exception as e:
        with print_lock:
            print(f"   ✗ Error: {e}")
        return None
    finally:
        for p in to_cleanup:
            if p and p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass


EXCEL_COLUMNS = [
    "Source", "Source Path", "Target", "Target Path", "Prompt", "Style", "Model Used",
    "Duration (seconds)", "Cost Kling ($)", "Cost style image ($)", "Total Cost ($)",
]


def _row_to_excel_dict(r: dict) -> dict:
    return {
        "Source": r.get("source", ""),
        "Source Path": r.get("source_path", ""),
        "Target": r.get("target", ""),
        "Target Path": r.get("target_path", ""),
        "Prompt": r.get("prompt", ""),
        "Style": r.get("style", ""),
        "Model Used": r.get("model_used", ""),
        "Duration (seconds)": r.get("duration_seconds", 0),
        "Cost Kling ($)": round(r.get("cost_kling", 0), 4),
        "Cost style image ($)": round(r.get("cost_style_image", 0), 4),
        "Total Cost ($)": round(r.get("cost", 0), 4),
    }


def append_row_to_excel(row: dict, excel_path: Path) -> None:
    """Append one result row to the Excel file; create file with headers if it does not exist."""
    new_row = _row_to_excel_dict(row)
    if excel_path.exists():
        df = pd.read_excel(excel_path, engine="openpyxl")
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        df = pd.DataFrame([new_row])
    df.to_excel(excel_path, index=False, engine="openpyxl")
    with print_lock:
        print(f"   📊 Excel updated: {excel_path.name}")


# ============================================================================
# MAIN
# ============================================================================

def run_stylize(
    video_folder: Path,
    output_folder: Path = None,
    openai_api_key: str = None,
    fal_api_key: str = None,
    single_video_path: Path = None,
) -> list:
    """
    Run stylization on all videos in video_folder. Update Excel after each video.
    Returns list of result dicts (one per successful video): source, target, prompt, style, model_used, cost, etc.

    API keys can be passed in or read from env: OPENAI_API_KEY, FAL_API_KEY.
    If single_video_path is set, only that video is processed (video_folder still used as base for discovery).
    """
    if output_folder is None:
        output_folder = video_folder / "stylized_output"
    video_folder = Path(video_folder)
    output_folder = Path(output_folder)

    openai_key = openai_api_key or os.getenv("OPENAI_API_KEY")
    fal_key = fal_api_key or os.getenv("FAL_API_KEY")
    if not openai_key:
        raise ValueError("OPENAI_API_KEY not set (pass openai_api_key or set OPENAI_API_KEY in env)")
    if not fal_key:
        raise ValueError("FAL_API_KEY not set (pass fal_api_key or set FAL_API_KEY in env)")
    if single_video_path is not None:
        single_video_path = Path(single_video_path)
        if not single_video_path.exists() or not single_video_path.is_file():
            return []
        videos = [single_video_path]
    else:
        if not video_folder.exists() or not video_folder.is_dir():
            raise FileNotFoundError(f"Folder not found: {video_folder}")
        exts = [".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"]
        seen = set()
        videos = []
        for ext in exts:
            for p in video_folder.glob(f"*{ext}") or []:
                key = p.resolve().as_posix().lower()
                if key not in seen:
                    seen.add(key)
                    videos.append(p)
            for p in video_folder.glob(f"*{ext.upper()}") or []:
                key = p.resolve().as_posix().lower()
                if key not in seen:
                    seen.add(key)
                    videos.append(p)
        if not videos:
            return []

    output_folder.mkdir(parents=True, exist_ok=True)
    excel_path = output_folder / "stylization_summary.xlsx"
    print(f"\n📁 Input: {video_folder}")
    print(f"📁 Output: {output_folder}")
    print(f"📹 Videos: {len(videos)}\n")

    results = []
    for i, vp in enumerate(videos):
        print(f"\n[{i+1}/{len(videos)}] {vp.name}")
        row = process_one_video(vp, output_folder, openai_key, fal_key)
        if row is not None:
            results.append(row)
            append_row_to_excel(row, excel_path)
    print(f"\n✓ Done: {len(results)}/{len(videos)} stylized")
    print(f"📁 Output: {output_folder}")
    print(f"📊 Excel: {excel_path}\n")
    return results


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    video_folder = Path(sys.argv[1])
    output_folder = Path(sys.argv[2]) if len(sys.argv) > 2 else video_folder / "stylized_output"
    try:
        run_stylize(video_folder, output_folder)
    except (ValueError, FileNotFoundError) as e:
        print(f"✗ {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()