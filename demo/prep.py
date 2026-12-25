# -*- coding: utf-8 -*-
"""
RadAI Demo - Audio Pre-generation
==================================
Run this ONCE before running demo.py. It calls gTTS for each label,
converts the audio to WAV, and saves it to demo/demo_audio_cache/.

After this runs, demo.py skips all network calls and finishes in ~10 seconds.

Usage (from the demo/ directory):
    python prep.py
"""

import os, sys, subprocess, tempfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

try:
    import imageio_ffmpeg
    from gtts import gTTS
    from pydub import AudioSegment
except ImportError as e:
    print(f"[!] Missing package: {e}")
    print("    Run:  pip install -r requirements.txt  (from the repo root)")
    sys.exit(1)

import pydub.utils as _pu
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
_pu.get_encoder_name = lambda: FFMPEG
_pu.get_prober_name  = lambda: FFMPEG
AudioSegment.converter = FFMPEG
AudioSegment.ffmpeg    = FFMPEG
AudioSegment.ffprobe   = FFMPEG

DEMO_DIR  = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(DEMO_DIR, "demo_audio_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# Must match EDUCATIONAL_BODY in demo.py exactly
CLIPS = {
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

def cache_filename(label):
    safe = label.lower().replace(" ", "_").replace(".", "").replace("/", "_")
    return os.path.join(CACHE_DIR, f"{safe}.wav")

print("\nRadAI - Pre-generating audio cache")
print("=" * 38)

for i, (label, text) in enumerate(CLIPS.items(), 1):
    out_wav = cache_filename(label)
    if os.path.exists(out_wav):
        size_kb = os.path.getsize(out_wav) // 1024
        print(f"  [{i}/{len(CLIPS)}] SKIP (cached)  {label!r}  ({size_kb} KB)")
        continue

    print(f"  [{i}/{len(CLIPS)}] Generating    {label!r} ...", end=" ", flush=True)
    mp3 = tempfile.mktemp(suffix=".mp3")
    gTTS(text=text, lang="en", slow=False).save(mp3)
    subprocess.run([FFMPEG, "-y", "-i", mp3, out_wav], capture_output=True, check=True)
    os.remove(mp3)
    size_kb = os.path.getsize(out_wav) // 1024
    print(f"done  ({size_kb} KB)")

print()
print("  Cache written to: demo/demo_audio_cache/")
print("  You can now run:  python demo.py")
print()
