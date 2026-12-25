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

Usage (from the repo root):
    cd demo
    python prep.py   # run once to cache audio
    python demo.py
"""

import os, sys, math, tempfile, subprocess

# Force UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Allow imports from pipeline/
REPO_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINE   = os.path.join(REPO_ROOT, "pipeline")
sys.path.insert(0, PIPELINE)

# ── Dependency check ──────────────────────────────────────────────────────────
def _check_deps():
    missing = []
    for pkg in ("imageio_ffmpeg", "pydub"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg.replace("_", "-"))
    if missing:
        print("\n[!] Missing packages:", ", ".join(missing))
        print("    Run:  pip install -r requirements.txt  (from the repo root)")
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
DEMO_DIR   = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(DEMO_DIR, "output_videos")
CACHE_DIR  = os.path.join(DEMO_DIR, "demo_audio_cache")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Demo case ─────────────────────────────────────────────────────────────────
# This case has 7 findings: sternotomy wires, cardiomegaly, lung opacity,
# pulmonary edema, pleural effusion, aortic valve, prosthesis.
# The fixations.mp4 and frame PNGs must be placed in pipeline/<DEMO_FOLDER>/
DEMO_FOLDER = "91a45e29-dec09d3b-67e76f7f-bc7db2da-2a8e4e9f"
VIDEO_IN    = os.path.join(PIPELINE, DEMO_FOLDER, "fixations.mp4")
VIDEO_OUT   = os.path.join(OUTPUT_DIR, "DEMO_educational.mp4")

# Raw dictation labels from the radiologist (timestamp in seconds)
RAW_LABELS = [
    {"sentence": "Sternotomy wires.",  "timestamp": [0.80,  2.13]},
    {"sentence": "Cardiomegaly",       "timestamp": [2.13,  3.19]},
    {"sentence": "Lung Opacity",       "timestamp": [3.19,  6.11]},
    {"sentence": "Edema",              "timestamp": [6.11,  7.97]},
    {"sentence": "Effusion",           "timestamp": [10.10, 11.95]},
    {"sentence": "Aortic valve.",      "timestamp": [14.61, 16.21]},
    {"sentence": "Prosthesis.",        "timestamp": [18.60, 21.25]},
]

# Educational body text shown in the bottom caption bar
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

# ── Terminal output helpers ───────────────────────────────────────────────────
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

def banner():       print(BANNER)
def step(n, t, m):  print(f"\n  [{n}/{t}] {m}")
def ok(msg=""):     print(f"         [OK]  {msg}" if msg else "         [OK]")
def info(msg):      print(f"         *  {msg}")
def hr():           print("  " + "-" * 70)

# ── Helpers ───────────────────────────────────────────────────────────────────
def get_duration(path):
    r = subprocess.run([FFMPEG, "-i", path], capture_output=True, text=True)
    for line in r.stderr.splitlines():
        if "Duration:" in line:
            d = line.strip().split("Duration:")[1].split(",")[0].strip()
            h, m, s = d.split(":")
            return float(h) * 3600 + float(m) * 60 + float(s)
    return 0.0

def cache_filename(label):
    safe = label.lower().replace(" ", "_").replace(".", "").replace("/", "_")
    return os.path.join(CACHE_DIR, f"{safe}.wav")

def open_file(path):
    if sys.platform == "win32":
        os.startfile(path)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])

# ── Main pipeline ─────────────────────────────────────────────────────────────
def run():
    banner()
    total_steps = 5

    # ── Step 1: Verify input video ────────────────────────────────────────────
    step(1, total_steps, "Loading input fixation video")
    if not os.path.exists(VIDEO_IN):
        print(f"\n  [!] Input video not found: {VIDEO_IN}")
        print(f"\n      Place the case folder at:  pipeline/{DEMO_FOLDER}/")
        print(f"      It must contain fixations.mp4 and numbered frame PNGs.")
        print(f"      See README.md for details.")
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

    missing_cache = [item["sentence"] for item in RAW_LABELS
                     if not os.path.exists(cache_filename(item["sentence"]))]
    if missing_cache:
        print("\n  [!] Audio cache is missing. Run prep.py first:")
        print("        python prep.py")
        sys.exit(1)

    clip_data = []
    next_available_ms = 0

    for item in RAW_LABELS:
        label     = item["sentence"]
        cue_ms    = int(item["timestamp"][0] * 1000)
        wav       = cache_filename(label)
        start_ms  = max(cue_ms, next_available_ms)
        length_ms = len(AudioSegment.from_wav(wav))

        clip_data.append((wav, start_ms, length_ms, label))
        next_available_ms = start_ms + length_ms + 300
        info(f"Loaded  \"{label}\"  ({length_ms/1000:.1f}s)")

    ok("All clips loaded from cache")
    hr()

    # ── Step 4: Mix audio track + extend video if needed ─────────────────────
    step(4, total_steps, "Assembling audio track and extending video if needed")

    total_audio_ms = max(s + l for _, s, l, _ in clip_data) + 500
    total_ms       = max(int(math.ceil(duration * 1000)), total_audio_ms)
    track          = AudioSegment.silent(duration=total_ms)

    for wav, start_ms, _, _ in clip_data:
        track = track.overlay(AudioSegment.from_wav(wav), position=start_ms)

    audio_path       = tempfile.mktemp(suffix=".wav")
    track.export(audio_path, format="wav")
    audio_duration_s = len(track) / 1000.0
    extra_s          = max(0.0, audio_duration_s - duration)

    info(f"Video duration: {duration:.2f}s  |  Audio duration: {audio_duration_s:.2f}s")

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

    from caption_style import build_filter
    clips_for_filter = [
        {
            "label": label,
            "body":  EDUCATIONAL_BODY.get(label, label),
            "t_in":  start_ms / 1000.0,
            "t_out": (start_ms + length_ms) / 1000.0,
        }
        for _, start_ms, length_ms, label in clip_data
    ]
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

    os.remove(audio_path)
    for p in cleanup_temps:
        if os.path.exists(p):
            os.remove(p)

    if r2.returncode != 0:
        print("\n  [!] ffmpeg error:\n", r2.stderr[-600:])
        sys.exit(1)

    size_kb = os.path.getsize(VIDEO_OUT) // 1024
    ok(f"Output: {VIDEO_OUT}")
    info(f"Size:   {size_kb:,} KB")
    hr()

    # ── Summary ───────────────────────────────────────────────────────────────
    print()
    print("  +----------------------------------------------------------+")
    print("  |                   PIPELINE COMPLETE                      |")
    print("  +----------------------------------------------------------+")
    print(f"  |  Input  : fixations.mp4  ({duration:.1f}s, eye-tracking video)    |")
    print(f"  |  Labels : {len(RAW_LABELS)} raw dictation labels -> educational audio   |")
    print(f"  |  Output : DEMO_educational.mp4  ({audio_duration_s:.1f}s, {size_kb:,} KB)         |")
    print("  +----------------------------------------------------------+")
    print()
    print("  Opening video...")
    open_file(VIDEO_OUT)
    print("  Done.")
    print()


if __name__ == "__main__":
    run()
