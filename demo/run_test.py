# -*- coding: utf-8 -*-
"""
RadAI - Single case test runner
================================
Runs the full pipeline on one case and opens the output video.

Change FOLDER to any case ID present in pipeline/ to test a different case.

Usage (from the demo/ directory):
    python run_test.py
"""

import os, sys, subprocess

# Allow imports from pipeline/
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINE  = os.path.join(REPO_ROOT, "pipeline")
sys.path.insert(0, PIPELINE)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from radai import process_folder, DATA, OUTPUT_DIR

FOLDER = "3886caca-be633d03-fc93f41c-7aea5d72-8097ccbf"

if FOLDER not in DATA:
    print(f"[!] Case '{FOLDER}' not found in DATA dict inside pipeline/radai.py")
    sys.exit(1)

process_folder(FOLDER, DATA[FOLDER])

video_out = os.path.join(OUTPUT_DIR, f"{FOLDER}.mp4")

if not os.path.exists(video_out):
    print(f"[!] Output video not found: {video_out}")
    sys.exit(1)

print(f"\nSaved to: {video_out}")
print("Opening video...")

if sys.platform == "win32":
    os.startfile(video_out)
elif sys.platform == "darwin":
    subprocess.Popen(["open", video_out])
else:
    subprocess.Popen(["xdg-open", video_out])
