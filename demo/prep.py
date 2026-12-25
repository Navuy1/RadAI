# -*- coding: utf-8 -*-
"""
RadAI Demo - Audio Pre-generation
==================================
Run this ONCE before recording your demo. It calls gTTS for each label,
converts the MP3s to WAV, and saves them to demo_audio_cache/.

After this runs, demo.py skips all network calls and finishes in ~10 seconds.

Usage:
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
    print("    Run:  pip install imageio-ffmpeg gTTS pydub")
    sys.exit(1)

import pydub.utils as _pu
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
_pu.get_encoder_name = lambda: FFMPEG
_pu.get_prober_name  = lambda: FFMPEG
AudioSegment.converter = FFMPEG
AudioSegment.ffmpeg    = FFMPEG
AudioSegment.ffprobe   = FFMPEG

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR  = os.path.join(BASE_DIR, "demo_audio_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# Must match EDUCATIONAL_AUDIO in demo.py exactly
CLIPS = {
    "Sternotomy wires.": (
        "Sternotomy wires are present, indicating prior open heart surgery. "
        "These metallic wires are used to close the sternum after cardiac surgery "
        "and are a permanent finding on subsequent chest X-rays."
    ),
    "Cardiomegaly": (
        "Cardiomegaly is present. The heart appears enlarged, with a cardiothoracic ratio "
        "greater than 0.5 on a PA chest X-ray. This can indicate heart failure, "
        "cardiomyopathy, or pericardial effusion."
    ),
    "Lung Opacity": (
        "A lung opacity is present. Opacities on chest X-ray can represent "
        "consolidation from pneumonia, atelectasis, pulmonary edema, or mass. "
        "The pattern and distribution help narrow the differential diagnosis."
    ),
    "Edema": (
        "Pulmonary edema is present. This appears as bilateral perihilar haziness, "
        "Kerley B lines, and vascular redistribution. It is commonly caused by "
        "left heart failure leading to elevated pulmonary venous pressure."
    ),
    "Effusion": (
        "A pleural effusion is present. Fluid in the pleural space appears as "
        "blunting of the costophrenic angle on upright X-ray. Large effusions "
        "cause opacification of the hemithorax with mediastinal shift away."
    ),
    "Aortic valve.": (
        "The aortic valve is being assessed. The aortic valve sits at the outflow "
        "tract of the left ventricle. On X-ray, a prosthetic valve appears as a "
        "dense metallic or ring-shaped opacity in the cardiac silhouette."
    ),
    "Prosthesis.": (
        "A prosthetic heart valve is identified. Mechanical valves appear as "
        "dense metallic structures, while bioprosthetic valves may be less visible. "
        "Their position should be verified on every post-operative chest X-ray."
    ),
}

def cache_filename(label):
    # Sanitize label to a safe filename
    safe = label.lower().replace(" ", "_").replace(".", "").replace("/", "_")
    return os.path.join(CACHE_DIR, f"{safe}.wav")

print("\nRadAI Demo - Pre-generating audio cache")
print("=" * 42)

total = len(CLIPS)
for i, (label, text) in enumerate(CLIPS.items(), 1):
    out_wav = cache_filename(label)
    if os.path.exists(out_wav):
        size_kb = os.path.getsize(out_wav) // 1024
        print(f"  [{i}/{total}] SKIP (cached)  {label!r}  ({size_kb} KB)")
        continue

    print(f"  [{i}/{total}] Generating    {label!r} ...", end=" ", flush=True)
    mp3 = tempfile.mktemp(suffix=".mp3")
    gTTS(text=text, lang="en", slow=False).save(mp3)
    subprocess.run([FFMPEG, "-y", "-i", mp3, out_wav], capture_output=True, check=True)
    os.remove(mp3)
    size_kb = os.path.getsize(out_wav) // 1024
    print(f"done  ({size_kb} KB)")

print()
print("  Cache written to: demo_audio_cache/")
print("  You can now run:  python demo.py")
print()
