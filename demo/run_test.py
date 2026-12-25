import sys, os
sys.path.insert(0, '.')
from radai import process_folder, DATA, OUTPUT_DIR

FOLDER = '3886caca-be633d03-fc93f41c-7aea5d72-8097ccbf'

process_folder(FOLDER, DATA[FOLDER])

video_out = os.path.join(OUTPUT_DIR, f"{FOLDER}.mp4")
print(f"\nSaved to: {video_out}")
print("Opening video...")
os.startfile(video_out)
