# RadAI — Radiologist Attention + AI Educational Video Generator

RadAI is a pipeline that takes chest X-ray eye-tracking recordings from radiologists
and automatically generates educational videos. Each video shows the radiologist's
visual attention (a heatmap) synchronized with AI-narrated explanations of every
finding they dictated.

Research Paper Accepted and Presented @ 2026 IEEE MIT URTC

---

![Architecture](docs/architecture_diagram.png)

---

## What the pipeline does

1. Takes a `fixations.mp4` — a recording of where a radiologist's eyes moved while reading a chest X-ray
2. Maps each raw dictation label (e.g. "Cardiomegaly") to a plain-English educational expansion
3. Generates text-to-speech audio for each expansion, timed to the radiologist's original reading rhythm
4. Burns synchronized captions into the video (cyan label top-left, educational text in a bottom bar)
5. Outputs a finished educational video at 30 fps

---

## Repository structure

```
radai/
├── pipeline/
│   ├── radai.py                   Main pipeline — processes all cases in bulk
│   ├── caption_style.py           Caption format (cyan label + black bar)
│   ├── educational_text.py        Educational expansions for every radiologist label
│   ├── build_educational_videos.py  Advanced dual-panel video builder with heatmaps
│   └── evaluate_videos.py         Clinical accuracy evaluation (NSS, AUC, KL, DTp, SIM, ARO)
├── demo/
│   ├── demo.py                    MIT portfolio demo — runs one case live
│   ├── prep.py                    Pre-generates TTS audio cache (run once before demo)
│   └── run_test.py                Single-case test runner
├── research/
│   ├── radai_model.py             MedGaze transformer model (runs on Colab/GPU)
│   └── scifairreverseengineer.py  Evaluation and scoring scripts
├── docs/
│   └── architecture_diagram.png
├── requirements.txt
└── .gitignore
```

---

## Setup

### Requirements

- Python 3.10 or later
- ffmpeg (the pipeline bundles it via `imageio-ffmpeg`, no separate install needed)
- Internet connection for the first run (gTTS calls Google's TTS API)

### Install

```bash
git clone https://github.com/<your-username>/radai.git
cd radai
pip install -r requirements.txt
```

---

## Running the demo

The demo runs the full pipeline on one real chest X-ray case and opens the output video.

**Step 1 — Add input data**

Place the case folder inside `pipeline/`. The folder should be named with its case UUID
and contain a `fixations.mp4` and numbered frame PNGs (`0_frame.png`, `1_frame.png`, ...):

```
pipeline/
└── 91a45e29-dec09d3b-67e76f7f-bc7db2da-2a8e4e9f/
    ├── fixations.mp4
    ├── 0_frame.png
    ├── 1_frame.png
    └── ...
```

The demo is pre-configured for case `91a45e29` (post-cardiac-surgery scan with 7 findings).
To use a different case, change the `DEMO_FOLDER` variable at the top of `demo/demo.py`.

**Step 2 — Pre-generate audio (run once, not on camera)**

```bash
cd demo
python prep.py
```

This calls gTTS once per label and caches the WAV files in `demo/demo_audio_cache/`.
It takes about 2 minutes. You only need to do this once.

**Step 3 — Run the demo**

```bash
python demo.py
```

The terminal walks through 5 steps and opens the finished video at the end.
The whole run takes under 10 seconds once the audio is cached.

---

## Running the full pipeline

To process all cases in bulk:

```bash
cd pipeline
python radai.py
```

This processes every folder in `pipeline/` whose name appears in the `DATA` dict
inside `radai.py`. Output videos are saved to `pipeline/output_videos/`.

To test a single case:

```bash
cd demo
python run_test.py
```

Change the `FOLDER` variable at the top of `run_test.py` to run a different case.

---

## Evaluating output videos

```bash
cd pipeline
python evaluate_videos.py
```

Runs six clinical accuracy metrics against each output video:

| Metric | Measures |
|--------|----------|
| NSS    | Normalised Scanpath Saliency — how well gaze aligns with salient regions |
| AUC    | Area under the ROC curve for fixation prediction |
| KL     | KL-divergence of gaze vs uniform — concentration of attention |
| DTp    | Dwell-time proportion on the finding region |
| SIM    | Similarity / histogram intersection with visual saliency |
| ARO    | Anatomical ROI overlap — gaze in the expected anatomical region |

Pass thresholds are drawn from the eye-tracking literature (Kundel 1978, Krupinski 2006,
Judd 2009, Bylinskii 2018).

---

## Research code

`research/radai_model.py` contains the MedGaze transformer model used to predict
radiologist scanpaths. It is a PyTorch implementation designed to run on Google Colab
with a GPU. It is not required to run the video pipeline.

`research/scifairreverseengineer.py` contains the time-overlap and IoU evaluation
scripts used in the research paper.

---

## Paper

> **RadAI: Gaze-Intention Fusion Pipeline for Attention-Guided Educational Videos
> in Chest X-Ray Interpretation**
> MIT URTC 2026

---

## Dependencies

| Package | Used for |
|---------|----------|
| `gTTS` | Text-to-speech narration |
| `pydub` | Audio assembly |
| `imageio-ffmpeg` | Bundled ffmpeg binary |
| `opencv-python` | Frame extraction and heatmap processing |
| `Pillow` | Image compositing in advanced builder |
| `numpy` | Numerical operations |
| `scipy` | Gaussian filtering in evaluation |
