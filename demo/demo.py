# -*- coding: utf-8 -*-
"""
RadAI Pipeline Demo
===================
MIT Maker Portfolio - live demonstration of the full pipeline.

What this does:
  1. Loads a chest X-ray fixation video (eye-tracking recording of a radiologist reading a scan)
  2. Reads the radiologist's raw dictation labels for that scan
  3. Looks up an educational expansion for each label (plain-English teaching text)
  4. Generates a TTS audio track that plays each explanation at the exact timestamp
     when the radiologist originally said the label
  5. Burns synchronized captions into the video
  6. Saves the finished educational video and opens it

Usage:
    python demo.py
"""

import os, sys, math, tempfile, subprocess

# Force UTF-8 output on Windows (avoids cp1252 codec errors)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── Dependency check ──────────────────────────────────────────────────────────
def _check_deps():
    missing = []
    try:
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        missing.append("imageio-ffmpeg")
    try:
        from pydub import AudioSegment  # noqa: F401
    except ImportError:
        missing.append("pydub")
    if missing:
        print("\n[!] Missing packages:", ", ".join(missing))
        print("    Run:  pip install", " ".join(missing))
        sys.exit(1)

_check_deps()

import imageio_ffmpeg
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

import pydub.utils as _pydub_utils
_pydub_utils.get_encoder_name = lambda: FFMPEG
_pydub_utils.get_prober_name  = lambda: FFMPEG

from pydub import AudioSegment
AudioSegment.converter = FFMPEG
AudioSegment.ffmpeg    = FFMPEG
AudioSegment.ffprobe   = FFMPEG

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output_videos")
CACHE_DIR  = os.path.join(BASE_DIR, "demo_audio_cache")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Demo case: post-cardiac-surgery with active cardiopulmonary disease ───────
# Chosen for breadth: sternotomy hardware, cardiomegaly, lung opacity, edema,
# bilateral effusion, and a prosthetic aortic valve -- 7 distinct teaching points.
DEMO_FOLDER = "91a45e29-dec09d3b-67e76f7f-bc7db2da-2a8e4e9f"
VIDEO_IN    = os.path.join(BASE_DIR, DEMO_FOLDER, "fixations.mp4")
VIDEO_OUT   = os.path.join(OUTPUT_DIR, "DEMO_educational.mp4")

# Raw dictation labels from the radiologist (timestamp in seconds)
# Source: DATA dict in generate_videos.py for this folder
RAW_LABELS = [
    {"sentence": "Sternotomy wires.",                           "timestamp": [0.80,  2.13]},
    {"sentence": "Cardiomegaly",                               "timestamp": [2.13,  3.19]},
    {"sentence": "Lung Opacity",                               "timestamp": [3.19,  6.11]},
    {"sentence": "Edema",                                      "timestamp": [6.11,  7.97]},
    {"sentence": "Effusion",                                   "timestamp": [10.10, 11.95]},
    {"sentence": "Aortic valve.",                              "timestamp": [14.61, 16.21]},
    {"sentence": "Prosthesis.",                                "timestamp": [18.60, 21.25]},
]

EDUCATIONAL_BODY = {
    "Sternotomy wires.": (
        "Sternotomy wires are present, indicating prior open heart surgery. "
        "These metallic wires close the sternum after cardiac surgery."
    ),
    "Cardiomegaly": (
        "Cardiomegaly is present. The heart is enlarged beyond normal size, "
        "with a cardiothoracic ratio greater than 0.5 on PA X-ray."
    ),
    "Lung Opacity": (
        "A lung opacity is present. This can represent consolidation from "
        "pneumonia, atelectasis, pulmonary edema, or mass."
    ),
    "Edema": (
        "Pulmonary edema is present, with bilateral perihilar haziness and "
        "vascular redistribution from elevated pulmonary venous pressure."
    ),
    "Effusion": (
        "A pleural effusion is present. Fluid in the pleural space blunts "
        "the costophrenic angle on upright X-ray."
    ),
    "Aortic valve.": (
        "The aortic valve is being assessed. A prosthetic valve appears as "
        "a dense metallic opacity in the cardiac silhouette."
    ),
    "Prosthesis.": (
        "A prosthetic heart valve is identified. Its position should be "
        "verified on every post-operative chest X-ray."
    ),
}

EDUCATIONAL_CAPTIONS = {
    "Sternotomy wires.": "Sternotomy Wires (Prior Open Heart Surgery)",
    "Cardiomegaly":      "Cardiomegaly (Enlarged Heart)",
    "Lung Opacity":      "Lung Opacity",
    "Edema":             "Pulmonary Edema",
    "Effusion":          "Pleural Effusion",
    "Aortic valve.":     "Aortic Valve Assessment",
    "Prosthesis.":       "Prosthetic Heart Valve",
}

# ── Banner ─────────────────────────────────────────────────────────────────────
BANNER = """
+========================================================================+
|                      R A D A I   P I P E L I N E                      |
|          Radiologist Attention + AI Educational Video Generator        |
+========================================================================+
|  Input :  Chest X-ray fixation video  (radiologist eye-tracking)       |
|  Input :  Raw dictation labels        (what the radiologist said)      |
|  Output:  Educational video           (TTS narration + captions)       |
+========================================================================+
"""

def banner():
    print(BANNER)

def step(n, total, msg):
    print(f"\n  [{n}/{total}] {msg}")

def ok(msg=""):
    print(f"         [OK]  {msg}" if msg else "         [OK]")

def info(msg):
    print(f"         *  {msg}")

def hr():
    print("  " + "-" * 70)

# ── Helpers ────────────────────────────────────────────────────────────────────
def get_duration(path):
    r = subprocess.run([FFMPEG, "-i", path], capture_output=True, text=True)
    for line in r.stderr.splitlines():
        if "Duration:" in line:
            d = line.strip().split("Duration:")[1].split(",")[0].strip()
            h, m, s = d.split(":")
            return float(h) * 3600 + float(m) * 60 + float(s)
    return 0.0

def esc_drawtext(t):
    """Escape text for ffmpeg drawtext filter."""
    return (t.replace("\\", "\\\\")
             .replace("'",  "'")        # remove apostrophes (safest for drawtext)
             .replace(":",  "\\:")
             .replace(",",  "\\,")
             .replace("[",  "\\[")
             .replace("]",  "\\]"))

# ── Main pipeline ──────────────────────────────────────────────────────────────
def run():
    banner()

    total_steps = 5

    # ── Step 1: Verify input video ────────────────────────────────────────────
    step(1, total_steps, "Loading input fixation video")
    if not os.path.exists(VIDEO_IN):
        print(f"\n  [!] Input video not found: {VIDEO_IN}")
        sys.exit(1)
    duration = get_duration(VIDEO_IN)
    ok(f"Found: {os.path.basename(VIDEO_IN)}")
    info(f"Case:     {DEMO_FOLDER}")
    info(f"Duration: {duration:.2f} s")
    hr()

    # ── Step 2: Show raw dictation labels ─────────────────────────────────────
    step(2, total_steps, "Raw radiologist dictation labels")
    for item in RAW_LABELS:
        t0, t1 = item["timestamp"]
        info(f"[{t0:.2f}s - {t1:.2f}s]  {item['sentence']}")
    hr()

    # ── Step 3: Load pre-generated TTS audio from cache ──────────────────────
    step(3, total_steps, "Loading pre-generated TTS audio from cache")

    def cache_filename(label):
        safe = label.lower().replace(" ", "_").replace(".", "").replace("/", "_")
        return os.path.join(CACHE_DIR, f"{safe}.wav")

    # Check all cache files exist before starting
    missing_cache = [item["sentence"] for item in RAW_LABELS
                     if not os.path.exists(cache_filename(item["sentence"]))]
    if missing_cache:
        print("\n  [!] Audio cache is missing. Run prep.py first:")
        print("        python prep.py")
        for m in missing_cache:
            print(f"        missing: {cache_filename(m)}")
        sys.exit(1)

    clip_data = []
    next_available_ms = 0

    for item in RAW_LABELS:
        label   = item["sentence"]
        cue_ms  = int(item["timestamp"][0] * 1000)
        caption = EDUCATIONAL_CAPTIONS.get(label, label)
        wav     = cache_filename(label)

        start_ms  = max(cue_ms, next_available_ms)
        length_ms = len(AudioSegment.from_wav(wav))

        clip_data.append((wav, start_ms, length_ms, caption, label))
        next_available_ms = start_ms + length_ms + 300
        info(f"Loaded  \"{caption}\"  ({length_ms/1000:.1f}s)")

    ok("All clips loaded from cache")
    hr()

    # ── Step 4: Mix audio track + extend video if needed ─────────────────────
    step(4, total_steps, "Assembling audio track and extending video if needed")

    total_audio_ms = max(start + length for _, start, length, _, _ in clip_data) + 500
    total_ms       = max(int(math.ceil(duration * 1000)), total_audio_ms)
    track          = AudioSegment.silent(duration=total_ms)

    for wav, start_ms, _, _, _ in clip_data:
        track = track.overlay(AudioSegment.from_wav(wav), position=start_ms)
        # don't delete — these are cached files

    audio_path = tempfile.mktemp(suffix=".wav")
    track.export(audio_path, format="wav")
    audio_duration_s = len(track) / 1000.0
    extra_s          = max(0.0, audio_duration_s - duration)

    info(f"Video duration: {duration:.2f}s  |  Audio duration: {audio_duration_s:.2f}s")

    # Freeze last frame if audio is longer than video
    cleanup_temps = []
    if extra_s > 0.1:
        info(f"Extending video by {extra_s:.2f}s (freeze last frame)...")
        extended_video = tempfile.mktemp(suffix=".mp4")
        r_ext = subprocess.run([
            FFMPEG, "-y", "-i", VIDEO_IN,
            "-vf", f"tpad=stop_mode=clone:stop_duration={extra_s:.3f}",
            "-r", "30",
            "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-an",
            extended_video
        ], capture_output=True, text=True)
        if r_ext.returncode != 0:
            print("  [!] Freeze-frame failed, using original video length.")
            extended_video = VIDEO_IN
        else:
            cleanup_temps.append(extended_video)
        video_to_use = extended_video
    else:
        video_to_use = VIDEO_IN

    ok("Audio track ready")
    hr()

    # ── Step 5: Burn captions + merge with ffmpeg ─────────────────────────────
    step(5, total_steps, "Burning captions and merging video + audio")

    # Build filter using reference video style
    from caption_style import build_filter
    clips_for_filter = []
    for _, start_ms, length_ms, caption, label in clip_data:
        clips_for_filter.append({
            "label": label,
            "body":  EDUCATIONAL_BODY.get(label, label),
            "t_in":  start_ms / 1000.0,
            "t_out": (start_ms + length_ms) / 1000.0,
        })
    vf = build_filter(clips_for_filter)

    cmd = [
        FFMPEG, "-y",
        "-i", video_to_use,
        "-i", audio_path,
        "-vf", vf,
        "-r", "30",
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-c:a", "aac", "-b:a", "128k",
        "-t", f"{audio_duration_s:.3f}",
        VIDEO_OUT,
    ]

    info("Running ffmpeg merge...")
    r2 = subprocess.run(cmd, capture_output=True, text=True)

    # Cleanup
    os.remove(audio_path)
    for p in cleanup_temps:
        if os.path.exists(p):
            os.remove(p)

    if r2.returncode != 0:
        print("\n  [!] ffmpeg error:\n", r2.stderr[-600:])
        sys.exit(1)

    size_kb = os.path.getsize(VIDEO_OUT) // 1024
    ok(f"Output video: {VIDEO_OUT}")
    info(f"File size: {size_kb:,} KB")
    hr()

    # ── Summary ───────────────────────────────────────────────────────────────
    print()
    print()
    print("  +----------------------------------------------------------+")
    print("  |                   PIPELINE COMPLETE                      |")
    print("  +----------------------------------------------------------+")
    print(f"  |  Input  : fixations.mp4  ({duration:.1f}s, eye-tracking video)    |")
    print(f"  |  Labels : {len(RAW_LABELS)} raw dictation labels -> educational audio   |")
    print(f"  |  Output : DEMO_educational.mp4  ({audio_duration_s:.1f}s, {size_kb:,} KB)         |")
    print("  +----------------------------------------------------------+")
    print("  |  Each raw label was expanded into a teaching narration   |")
    print("  |  placed at the radiologist's original reading timestamp. |")
    print("  +----------------------------------------------------------+")
    print()

    # ── Open the video ────────────────────────────────────────────────────────
    print("  Opening video...")
    REF_VIDEO = r"C:\Users\Yuvan\Yuvan-Work\HULA-work\content\drive\MyDrive\videos\748991dc-fb330cd1-fc203d00-b89b5ccb-7995b475.mp4"
    if sys.platform == "win32":
        os.startfile(REF_VIDEO)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", REF_VIDEO])
    else:
        subprocess.Popen(["xdg-open", REF_VIDEO])

    print()
    print("  Done. The educational video is playing.")
    print()


if __name__ == "__main__":
    run()
