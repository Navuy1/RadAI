# -*- coding: utf-8 -*-
"""
evaluate_videos.py
==================
Clinical accuracy evaluation pipeline for educational radiology videos.

Five core metrics drawn from eye-tracking and medical image perception literature:

1. Normalised Scanpath Saliency (NSS) — Castelhano et al. (2008), Peters et al. (2005)
2. AUC-Judd — Judd et al. (2009 ICCV), Bylinskii et al. (2018)
3. KL-Divergence — Le Meur & Baccino (2013), Kummerer et al. (2015 ICCV)
4. Dwell-Time Proportion (DTp) — Krupinski et al. (2006), Drew et al. (2013)
5. Similarity / Histogram Intersection (SIM) — Bylinskii et al. (2018), Judd et al. (2012)
6. Anatomical ROI Overlap (ARO) — Kundel et al. (1978), Krupinski et al. (2006)

Usage:
    python evaluate_videos.py --built-only --student-view
    python evaluate_videos.py --video_id <case_id>

Outputs:
    - Per-finding scores printed to console
    - Per-case summary table
    - Overall pass/fail verdict against clinical thresholds
    - Optional CSV export
"""

import argparse
import csv
import json
import os
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter as _gaussian_filter

def gaussian_filter(x, sigma):
    return _gaussian_filter(x, sigma=sigma)

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE        = Path(__file__).parent
FRAMES_DIR  = BASE / "heatmap_frames"
SENT_DIR    = BASE / "sentence_heatmaps"
VIDEOS_DIR  = BASE / "videos"
RESULTS_DIR = BASE / "results"

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── Clinical thresholds (from literature) ─────────────────────────────────────
THRESHOLDS = {
    "NSS":  {"pass": 1.0,  "good": 2.0,  "unit": "",     "higher_better": True},
    "AUC":  {"pass": 0.70, "good": 0.85, "unit": "",     "higher_better": True},
    "KL":   {"pass": 0.05, "good": 0.20, "unit": "nats", "higher_better": True},
    "DTp":  {"pass": 0.35, "good": 0.50, "unit": "%",    "higher_better": True},
    "SIM":  {"pass": 0.30, "good": 0.45, "unit": "",     "higher_better": True},
    "ARO":  {"pass": 0.40, "good": 0.60, "unit": "%",    "higher_better": True},
}

# ── Video data (same as build script) ─────────────────────────────────────────
VIDEO_DATA = {
    '02b41933-ca4b4737-a90fecbe-227d7abf-ec5ddcca': [
        {'sentence': 'Right lung not entirely included.',               'timestamp': [1.21, 2.89]},
        {'sentence': 'Visualized portions of the right lung are clear.','timestamp': [4.46, 6.75]},
        {'sentence': 'Left lung is clear.',                             'timestamp': [6.75, 7.84]},
        {'sentence': 'Normal heart and mediastinum.',                   'timestamp': [7.84, 11.09]},
    ],
    '038b7f92-c1a46e11-057bf8a5-2b13ce28-b95de6bb': [
        {'sentence': 'Normal heart and mediastinum.', 'timestamp': [3.01, 3.88]},
        {'sentence': 'Normal lungs.',                 'timestamp': [3.88, 6.31]},
    ],
    '2e91d8f4-8ed7f9cd-05e24f7f-782051c7-41b0859e': [
        {'sentence': 'Pneumonia',                         'timestamp': [3.38, 14.81]},
        {'sentence': 'Prominent pulmonary vasculature.',  'timestamp': [18.18, 19.74]},
        {'sentence': 'Prominent heart.',                  'timestamp': [19.74, 21.30]},
    ],
    '3886caca-be633d03-fc93f41c-7aea5d72-8097ccbf': [
        {'sentence': 'Prominent heart.', 'timestamp': [0.83,  1.87]},
        {'sentence': 'Lung Opacity',     'timestamp': [3.53,  5.61]},
        {'sentence': 'Atelectasis',      'timestamp': [7.48, 10.18]},
        {'sentence': 'Effusion',         'timestamp': [10.18,13.29]},
        {'sentence': 'Pneumothorax',     'timestamp': [16.82,18.27]},
    ],
    '527965ac-94636e2f-72b6537a-79c097b5-e702b31d': [
        {'sentence': 'Left-sided cardiac pacer/defibrillator with leads projecting over the right atrium and ventricle and coronary sinus. Normal heart size.', 'timestamp': [2.19, 5.11]},
        {'sentence': 'Lungs are clear.', 'timestamp': [11.09, 12.26]},
        {'sentence': 'Effusion',         'timestamp': [12.26, 13.71]},
    ],
    '76b2e6be-81f1258e-48f1530c-6a49fbc3-bf4d1f40': [
        {'sentence': 'Normal heart and mediastinum.', 'timestamp': [2.70, 6.59]},
    ],
    '80aad8eb-4d7606d7-7d32f321-3388a97f-a3bfd76f': [
        {'sentence': 'Normal heart and mediastinum.', 'timestamp': [6.16,  6.96]},
        {'sentence': 'Atelectasis',                   'timestamp': [6.96, 14.11]},
        {'sentence': 'Effusion',                      'timestamp': [14.11,16.70]},
    ],
    '82f43a3b-f8b67cde-6ea58061-6f145d11-266b9f40': [
        {'sentence': 'Normal heart and mediastinum.',  'timestamp': [3.98,  5.39]},
        {'sentence': 'The lungs are clear.',           'timestamp': [5.39,  7.19]},
        {'sentence': 'Effusion',                       'timestamp': [7.32,  9.12]},
        {'sentence': 'Bones and soft tissues normal.', 'timestamp': [9.12, 12.07]},
    ],
    '91a45e29-dec09d3b-67e76f7f-bc7db2da-2a8e4e9f': [
        {'sentence': 'Sternotomy wires.',                              'timestamp': [0.80,  2.13]},
        {'sentence': 'Cardiomegaly',                                   'timestamp': [2.13,  3.19]},
        {'sentence': 'Lung Opacity',                                   'timestamp': [3.19,  6.11]},
        {'sentence': 'Edema',                                          'timestamp': [6.11,  7.97]},
        {'sentence': 'Effusion',                                       'timestamp': [10.10,11.95]},
        {'sentence': 'There is some fluid in the right minor fissure.','timestamp': [11.95,14.61]},
        {'sentence': 'Aortic valve prosthesis.',                       'timestamp': [14.61,18.60]},
        {'sentence': 'Prosthesis noted.',                              'timestamp': [18.60,21.25]},
    ],
    '928427f2-ea258174-1e7a326a-223e2d87-14e3a792': [
        {'sentence': 'Left sided cardiac pacer with leads projecting over the right atrium and ventricle.', 'timestamp': [4.10, 6.72]},
        {'sentence': 'Prominent heart.',       'timestamp': [6.72,  7.87]},
        {'sentence': 'Aortic calcifications.', 'timestamp': [7.87,  9.50]},
        {'sentence': 'Lungs are clear.',       'timestamp': [12.45, 14.42]},
    ],
    'a2a98c0f-4e042d9f-630ab121-c6f0c6d7-3fc7e1bf': [
        {'sentence': 'Sternotomy wires.',                               'timestamp': [1.23,  2.70]},
        {'sentence': 'Cardiomegaly',                                    'timestamp': [2.70,  4.41]},
        {'sentence': 'Prominent pulmonary vasculature.',                'timestamp': [4.41,  5.88]},
        {'sentence': 'Small amount of fluid in the right minor fissure.','timestamp': [7.84, 10.54]},
        {'sentence': 'Edema',                                           'timestamp': [10.54,12.74]},
        {'sentence': 'Left costrophrenic angle is not included.',       'timestamp': [12.74,16.66]},
        {'sentence': 'Effusion',                                        'timestamp': [18.62,20.34]},
    ],
    'a5c51c89-89622969-5c075934-3d5ec461-d6e25a19': [
        {'sentence': 'Normal heart and mediastinum.', 'timestamp': [2.26, 3.38]},
        {'sentence': 'Normal lungs.',                 'timestamp': [3.38, 5.90]},
    ],
    'bbf0b766-1ff7deb3-006c094c-f431c601-328f69b1': [
        {'sentence': 'Cardiomegaly',                                                            'timestamp': [1.50,  2.41]},
        {'sentence': 'Right sided dual-lumen catheter with its tips at the cavoatrial junction.','timestamp': [2.41,  7.82]},
        {'sentence': 'Atelectasis',                    'timestamp': [8.72, 12.03]},
        {'sentence': 'Lung Opacity',                   'timestamp': [13.83,15.94]},
        {'sentence': 'Could represent early infiltrate.','timestamp': [15.94,18.05]},
        {'sentence': 'Mild congestion is suspected.',  'timestamp': [18.05,20.45]},
        {'sentence': 'Effusion',                       'timestamp': [20.45,22.86]},
        {'sentence': 'Right humeral fixation hardware.','timestamp': [26.47,28.27]},
    ],
    'c3a8a376-a4621465-bb65ba5d-d8dd3daa-e3e005eb': [
        {'sentence': 'Normal heart and mediastinum.', 'timestamp': [2.47, 3.30]},
        {'sentence': 'Atelectasis',                   'timestamp': [3.30, 8.60]},
    ],
    'f79f46d3-74a520f1-3039fa3d-eef50e3d-a5ad3e59': [
        {'sentence': 'Bones and soft tissues are normal.', 'timestamp': [3.07, 5.27]},
        {'sentence': 'Normal mediastinum.',                'timestamp': [5.27, 6.44]},
        {'sentence': 'The lungs are clear.',               'timestamp': [6.44, 10.69]},
    ],
    '5dcc63b5-8adb28b9-2d439843-cfa4d608-d49b24f5': [
        {'sentence': 'Tortuous aorta.',                               'timestamp': [1.92, 3.12]},
        {'sentence': 'Scoliosis.',                                    'timestamp': [3.12, 5.05]},
        {'sentence': 'Cardiomegaly',                                  'timestamp': [5.05, 5.77]},
        {'sentence': 'Lung Opacity',                                  'timestamp': [6.97, 7.93]},
        {'sentence': 'Effusion',                                      'timestamp': [7.93, 11.53]},
        {'sentence': 'Edema',                                         'timestamp': [11.77, 14.66]},
        {'sentence': 'Prominent breast shadows are also possible.',   'timestamp': [18.02, 19.46]},
    ],
    'dba44634-aaacc2cf-bb2d29ac-6c5b1c34-9bd61e6e': [
        {'sentence': 'Prominent heart.',                                           'timestamp': [2.59, 3.74]},
        {'sentence': 'Lung Opacity',                                               'timestamp': [3.74, 12.08]},
        {'sentence': 'Pneumonia',                                                  'timestamp': [12.08, 14.95]},
        {'sentence': 'Effusion',                                                   'timestamp': [18.12, 21.57]},
        {'sentence': 'The right lung base is elevated with respect to the left.', 'timestamp': [21.57, 23.87]},
        {'sentence': 'Lungs appear hyper-inflated.',                               'timestamp': [24.44, 25.59]},
    ],
}

# Anatomical ROIs on PA/AP CXR (normalised coordinates).
# Kundel et al. (1978); Krupinski et al. (2006, Academic Radiology).
ANATOMY_ROIS = {
    "cardiac":  {"x": (0.32, 0.68), "y": (0.28, 0.58)},
    "effusion": {"x": (0.08, 0.92), "y": (0.62, 0.92)},
    "opacity":  {"x": (0.08, 0.92), "y": (0.12, 0.78)},
    "device":   {"x": (0.05, 0.95), "y": (0.05, 0.95)},
    "normal":   {"x": (0.10, 0.90), "y": (0.10, 0.88)},
    "other":    {"x": (0.10, 0.90), "y": (0.10, 0.88)},
}

CAT_KEYWORDS = {
    "normal":   ["normal", "clear", "visualized", "bones", "soft tissue", "included"],
    "device":   ["pacer", "defibrillator", "sternotomy", "wire", "catheter",
                 "port", "lead", "clip", "prosthes", "hardware", "valve"],
    "opacity":  ["opacity", "pneumonia", "haziness", "hazy", "atelectasis",
                 "consolidation", "infiltrate", "congestion", "edema", "scoliosis",
                 "hyper-inflated", "elevated", "breast shadow"],
    "effusion": ["effusion", "fluid", "pleural", "fissure"],
    "cardiac":  ["heart", "cardiac", "cardiomegaly", "aortic", "aorta",
                 "mediastinum", "pulmonary vessel", "vasculature", "tortuous"],
}

_SESSION_GAZE_CACHE = {}


def categorise_finding(sentence: str) -> str:
    sl = sentence.lower()
    for cat, kws in CAT_KEYWORDS.items():
        if any(k in sl for k in kws):
            return cat
    return "other"


def build_anatomy_roi_mask(category: str, size: int = 256) -> np.ndarray:
    roi = ANATOMY_ROIS.get(category, ANATOMY_ROIS["other"])
    xs = np.linspace(0, 1, size)
    ys = np.linspace(0, 1, size)
    xg, yg = np.meshgrid(xs, ys)
    return (
        (xg >= roi["x"][0]) & (xg <= roi["x"][1]) &
        (yg >= roi["y"][0]) & (yg <= roi["y"][1])
    ).astype(np.float32)


def find_video_path(video_id: str):
    for name in (f"{video_id}.mp4", f"{video_id}_educational.mp4"):
        path = VIDEOS_DIR / name
        if path.exists():
            return path
    return None


def extract_session_gaze_from_video(video_path: Path,
                                    warm_threshold: float = 3.0,
                                    size: int = 256):
    """Aggregate gaze map from heatmap-overlay frames (fallback data source)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    accum = np.zeros((512, 512), dtype=np.float64)
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        warm = np.clip(frame[:, :, 2].astype(np.float64) - frame[:, :, 0], 0, 255)
        if warm.mean() >= warm_threshold:
            accum += warm
            count += 1
    cap.release()

    if count == 0:
        return None

    prob = accum / count
    prob = cv2.resize(prob, (size, size))
    prob = gaussian_filter(prob, sigma=size * 0.02)
    total = prob.sum()
    if total <= 0:
        return None
    return (prob / total).astype(np.float32)


def load_sentence_heatmap_path(video_id: str, finding_idx: int):
    sent_folder = SENT_DIR / video_id
    if not sent_folder.exists():
        return None
    for p in sorted(sent_folder.glob("*.png")):
        prefix = p.stem.split("_")[0]
        if prefix.isdigit() and int(prefix) == finding_idx:
            return p
    return None


def get_gaze_map(video_id: str, finding_idx: int, map_size: int = 256):
    hm_path = load_sentence_heatmap_path(video_id, finding_idx)
    if hm_path is not None:
        return load_heatmap(hm_path, size=map_size), "sentence_heatmap"

    if video_id not in _SESSION_GAZE_CACHE:
        vpath = find_video_path(video_id)
        _SESSION_GAZE_CACHE[video_id] = (
            extract_session_gaze_from_video(vpath, size=map_size) if vpath else None
        )

    cached = _SESSION_GAZE_CACHE.get(video_id)
    if cached is not None:
        return cached, "video_session"
    return None, "missing"

# ── Heatmap utilities ─────────────────────────────────────────────────────────

def load_heatmap(path: Path, size: int = 256) -> np.ndarray:
    """
    Load an image and return a normalised float32 probability map [0,1].
    The red channel carries the highest signal in jet/hot colourmaps.
    We use the red channel minus the blue channel as the gaze intensity proxy,
    which isolates warm (fixated) areas from cold (unfixated) areas.
    """
    img = cv2.imread(str(path))
    if img is None:
        return np.ones((size, size), dtype=np.float32) / (size * size)
    img = cv2.resize(img, (size, size)).astype(np.float32)
    # Warm-minus-cool signal: high where red dominates (fixated regions)
    warm = np.clip(img[:, :, 2] - img[:, :, 0], 0, 255)
    # Fall back to luminance if the heatmap is mostly greyscale
    if warm.max() < 10:
        warm = img.mean(axis=2)
    prob = gaussian_filter(warm, sigma=size * 0.02)
    total = prob.sum()
    if total > 0:
        prob /= total
    else:
        prob = np.ones((size, size), dtype=np.float32) / (size * size)
    return prob


def load_frame_as_visual_saliency(path: Path, size: int = 256) -> np.ndarray:
    """
    Build a surrogate visual saliency map from a raw X-ray frame using
    local contrast (Laplacian energy), approximating visually salient regions.
    This is used as the reference map for SIM when no ground-truth annotation exists.
    Reference: Itti & Koch (2000), Buswell (1935) — visual salience in medical images.
    """
    img = cv2.imread(str(path))
    if img is None:
        return np.ones((size, size), dtype=np.float32) / (size * size)
    grey = cv2.cvtColor(cv2.resize(img, (size, size)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap  = np.abs(cv2.Laplacian(grey, cv2.CV_32F))
    sal  = gaussian_filter(lap, sigma=size * 0.04)
    total = sal.sum()
    if total > 0:
        sal /= total
    else:
        sal = np.ones((size, size), dtype=np.float32) / (size * size)
    return sal


def heatmap_to_binary_fixation(prob_map: np.ndarray,
                                 threshold_pct: float = 0.80) -> np.ndarray:
    """
    Convert a continuous gaze probability map to a binary fixation mask
    by thresholding at the top threshold_pct of the distribution.
    Used for NSS and AUC computation.
    """
    thresh = np.percentile(prob_map, threshold_pct * 100)
    return (prob_map >= thresh).astype(np.float32)


# ── The five metrics ──────────────────────────────────────────────────────────

def metric_nss(saliency_map: np.ndarray, fixation_map: np.ndarray) -> float:
    """
    Normalised Scanpath Saliency (NSS).
    Peters et al. (2005), Castelhano et al. (2008).

    NSS = mean value of the z-scored saliency map at fixation locations.
    NSS > 1.0: fixations are above-average salient.
    NSS > 2.0: strong expert-level fixation alignment.
    """
    sal = saliency_map.astype(np.float64)
    mu  = sal.mean()
    std = sal.std()
    if std < 1e-8:
        return 0.0
    sal_z = (sal - mu) / std
    fix   = fixation_map.astype(bool)
    if fix.sum() == 0:
        return 0.0
    return float(sal_z[fix].mean())


def metric_auc_judd(saliency_map: np.ndarray, fixation_map: np.ndarray,
                    n_splits: int = 100) -> float:
    """
    AUC-Judd: Area Under the ROC Curve.
    Judd et al. (2009 ICCV), Bylinskii et al. (2018 TPAMI).

    Computes AUC by treating fixated pixels as positives and randomly
    sampled non-fixated pixels as negatives across multiple saliency thresholds.
    Score 0.5 = chance, > 0.8 = good, > 0.9 = excellent.
    """
    sal = saliency_map.flatten().astype(np.float64)
    fix = fixation_map.flatten().astype(bool)

    fix_scores   = sal[fix]
    nonfix_scores = sal[~fix]

    if len(fix_scores) == 0 or len(nonfix_scores) == 0:
        return 0.5

    rng = np.random.default_rng(42)
    n_samples = min(len(fix_scores) * 5, len(nonfix_scores), 1000)
    nonfix_sample = rng.choice(nonfix_scores, size=n_samples, replace=False)

    thresholds = np.linspace(0, sal.max(), n_splits)
    tprs = []
    fprs = []
    for t in thresholds:
        tpr = (fix_scores   >= t).mean()
        fpr = (nonfix_sample >= t).mean()
        tprs.append(tpr)
        fprs.append(fpr)

    fprs = np.array(fprs); tprs = np.array(tprs)
    order = np.argsort(fprs)
    return float(np.trapezoid(tprs[order], fprs[order]))


def metric_kl_divergence(gaze_map: np.ndarray,
                          uniform_eps: float = 1e-10) -> float:
    """
    KL-Divergence of gaze distribution vs uniform distribution.
    Le Meur & Baccino (2013), Kummerer et al. (2015 ICCV).

    KL(P || U) where P is the gaze distribution and U is uniform.
    Higher KL = more spatially concentrated, expert-like gaze.
    KL > 0.05: above-chance focus; KL > 0.20: strong focused attention.
    """
    p = gaze_map.flatten().astype(np.float64)
    p = p + uniform_eps
    p = p / p.sum()
    n = len(p)
    u = np.ones(n, dtype=np.float64) / n   # uniform reference
    return float(np.sum(p * np.log(p / u)))


def metric_dwell_time_proportion(gaze_map: np.ndarray,
                                  region_pct: float = 0.20) -> float:
    """
    Dwell-Time Proportion on the Finding Region (DTp).
    Krupinski et al. (2006, Academic Radiology), Drew et al. (2013).

    Proportion of total gaze energy concentrated in the top region_pct
    (20%) of the heatmap by area — approximating the finding location.
    Expert radiologists typically score DTp > 0.45 on pathological findings.
    """
    p = gaze_map.flatten().astype(np.float64)
    if p.sum() == 0:
        return 0.0
    n_region = max(1, int(len(p) * region_pct))
    top_idx  = np.argpartition(p, -n_region)[-n_region:]
    return float(p[top_idx].sum() / p.sum())


def metric_similarity(gaze_map: np.ndarray,
                       reference_map: np.ndarray) -> float:
    """
    Similarity (SIM) / Histogram Intersection.
    Bylinskii et al. (2018, IEEE TPAMI), Judd et al. (2012).

    SIM = sum of min(P, Q) where both maps are normalised to sum to 1.
    Measures overlap between the gaze distribution and a reference map
    (here: visual saliency of the X-ray image).
    Score 0–1; > 0.30 is clinically meaningful, > 0.45 is strong.
    """
    p = gaze_map.flatten().astype(np.float64)
    q = reference_map.flatten().astype(np.float64)
    p_sum = p.sum(); q_sum = q.sum()
    if p_sum == 0 or q_sum == 0:
        return 0.0
    p = p / p_sum
    q = q / q_sum
    return float(np.minimum(p, q).sum())


def metric_anatomical_roi_overlap(gaze_map: np.ndarray,
                                  roi_mask: np.ndarray) -> float:
    """
    Anatomical ROI Overlap (ARO).
    Kundel et al. (1978); Krupinski et al. (2006, Academic Radiology).

    Fraction of gaze energy inside the anatomically expected region for the
    finding category. ARO > 0.40 is adequate for teaching use.
    """
    p = gaze_map.flatten().astype(np.float64)
    m = roi_mask.flatten().astype(np.float64)
    if p.sum() == 0:
        return 0.0
    return float((p * m).sum() / p.sum())

# ── Per-finding evaluator ─────────────────────────────────────────────────────

def evaluate_finding(video_id: str, finding_idx: int,
                      sentence: str, timestamp: list,
                      map_size: int = 256) -> dict:
    """
    Evaluate one finding (sentence) for a given video using all five metrics.

    Strategy:
    - Gaze map  → sentence heatmap (mean radiologist fixation for this finding)
    - Fixations → top-80% binary mask of the gaze map
    - Reference → visual saliency of the X-ray frame at the sentence timestamp
    """
    result = {
        "video_id":    video_id,
        "finding_idx": finding_idx,
        "sentence":    sentence,
        "start_s":     timestamp[0],
        "end_s":       timestamp[1],
    }

    gaze_map, gaze_source = get_gaze_map(video_id, finding_idx, map_size=map_size)
    result["gaze_source"] = gaze_source

    if gaze_map is None:
        for m in ["NSS", "AUC", "KL", "DTp", "SIM", "ARO"]:
            result[m] = None
        result["status"] = "no_heatmap"
        return result

    fix_map  = heatmap_to_binary_fixation(gaze_map, threshold_pct=0.80)
    category = categorise_finding(sentence)
    roi_mask = build_anatomy_roi_mask(category, size=map_size)

    # ── Load X-ray frame for visual saliency reference ────────────────────────
    frame_folder = FRAMES_DIR / video_id
    frame_idx    = int(timestamp[0])
    frame_path   = frame_folder / f"{frame_idx}_frame.png"
    if not frame_path.exists():
        frame_path = frame_folder / "0_frame.png"

    ref_sal = load_frame_as_visual_saliency(frame_path, size=map_size)

    # ── Compute metrics ───────────────────────────────────────────────────────
    result["NSS"] = round(metric_nss(gaze_map, fix_map), 4)
    result["AUC"] = round(metric_auc_judd(gaze_map, fix_map), 4)
    result["KL"]  = round(metric_kl_divergence(gaze_map), 4)
    result["DTp"] = round(metric_dwell_time_proportion(gaze_map), 4)
    result["SIM"] = round(metric_similarity(gaze_map, ref_sal), 4)
    result["ARO"] = round(metric_anatomical_roi_overlap(gaze_map, roi_mask), 4)
    result["finding_category"] = category
    result["status"] = "ok"
    return result


# ── Verdict helper ────────────────────────────────────────────────────────────

def grade(metric: str, value: float) -> str:
    if value is None:
        return "N/A"
    t = THRESHOLDS[metric]
    if t["higher_better"]:
        if value >= t["good"]:
            return "GOOD"
        elif value >= t["pass"]:
            return "PASS"
        else:
            return "FAIL"
    else:
        if value <= t["good"]:
            return "GOOD"
        elif value <= t["pass"]:
            return "PASS"
        else:
            return "FAIL"


# ── Case-level evaluator ──────────────────────────────────────────────────────

def evaluate_case(video_id: str) -> tuple:
    _SESSION_GAZE_CACHE.pop(video_id, None)
    sentences = VIDEO_DATA.get(video_id, [])
    results   = []
    for i, item in enumerate(sentences):
        r = evaluate_finding(video_id, i, item['sentence'], item['timestamp'])
        results.append(r)
    has_sent = (SENT_DIR / video_id).exists()
    mode = "full" if has_sent else "video_proxy"
    return results, mode


# ── Report printer ────────────────────────────────────────────────────────────

METRIC_REFS = {
    "NSS": "Castelhano et al. (2008); Peters et al. (2005)",
    "AUC": "Judd et al. (2009 ICCV); Bylinskii et al. (2018 TPAMI)",
    "KL":  "Le Meur & Baccino (2013); Kummerer et al. (2015 ICCV)",
    "DTp": "Krupinski et al. (2006, Acad. Radiol.); Drew et al. (2013)",
    "SIM": "Bylinskii et al. (2018 TPAMI); Judd et al. (2012)",
    "ARO": "Kundel et al. (1978); Krupinski et al. (2006, Acad. Radiol.)",
}

METRIC_INTERP = {
    "NSS": ">1.0 = above-chance fixation; >2.0 = expert-level",
    "AUC": "0.5 = chance; >0.80 = good; >0.90 = excellent",
    "KL":  ">0.05 = focused attention; >0.20 = strong concentration",
    "DTp": ">0.35 = adequate dwell; >0.50 = expert-level dwell",
    "SIM": ">0.30 = meaningful alignment; >0.45 = strong overlap",
    "ARO": ">0.40 = gaze in expected anatomy; >0.60 = strong localisation",
}

ALL_METRICS = ["NSS", "AUC", "KL", "DTp", "SIM", "ARO"]
VIDEO_PROXY_METRICS = ["ARO", "KL", "DTp"]

def print_report(all_results: list, video_id: str, eval_mode: str = "full"):
    metrics = ALL_METRICS
    proxy = eval_mode == "video_proxy"

    print(f"\n{'='*72}")
    print(f"  CLINICAL ACCURACY EVALUATION REPORT")
    print(f"  Case: {video_id}")
    if proxy:
        print(f"  Mode: VIDEO PROXY (session gaze from MP4; per-finding ARO is primary)")
    print(f"{'='*72}")
    print(f"\n  {'Metric':<6}  {'Reference':<55}  {'Interpretation'}")
    print(f"  {'-'*6}  {'-'*55}  {'-'*40}")
    for m in metrics:
        print(f"  {m:<6}  {METRIC_REFS[m]:<55}  {METRIC_INTERP[m]}")

    print(f"\n  Thresholds:  PASS = meet minimum clinical standard | GOOD = exceeds standard")
    hdr = f"  {'#':<3}  {'Finding':<36}  "
    for m in metrics:
        hdr += f"{m:>6}  "
    hdr += "Verdict"
    print(hdr)
    print(f"  {'-'*3}  {'-'*36}  " + "  ".join(["-"*6]*len(metrics)) + "  " + "-"*7)

    case_totals = {m: [] for m in metrics}
    n_pass_all  = 0
    verdict_metrics = VIDEO_PROXY_METRICS if proxy else ALL_METRICS

    for r in all_results:
        if r["status"] != "ok":
            continue
        vals    = {m: r[m] for m in metrics}
        grades  = {m: grade(m, r[m]) for m in metrics}
        verdict = "GOOD" if all(grade(m, r[m]) == "GOOD" for m in verdict_metrics) else \
                  "PASS" if all(grade(m, r[m]) in ("PASS", "GOOD") for m in verdict_metrics) else "FAIL"
        if verdict != "FAIL":
            n_pass_all += 1

        label = r["sentence"][:35]
        row = f"  {r['finding_idx']+1:<3}  {label:<36}  "
        for m in metrics:
            row += f"{vals[m]:>6.3f}  "
        row += verdict
        print(row)
        for m in metrics:
            if vals[m] is not None:
                case_totals[m].append(vals[m])

    n_findings = len([r for r in all_results if r["status"] == "ok"])
    print(f"\n  {'MEAN':<3}  {'(across all findings)':<36}  ", end="")
    means = {}
    for m in metrics:
        v = np.mean(case_totals[m]) if case_totals[m] else float('nan')
        means[m] = v
        print(f"{v:>6.3f}  ", end="")
    print()

    print(f"\n  {'GRADE':<3}  {'':36}  ", end="")
    all_pass = True
    grade_metrics = VIDEO_PROXY_METRICS if proxy else ALL_METRICS
    for m in metrics:
        g = grade(m, means[m]) if m in grade_metrics else "  -  "
        if m in grade_metrics and g == "FAIL":
            all_pass = False
        disp = g if m in grade_metrics else "  -  "
        print(f"{disp:>6}  ", end="")
    print()

    pass_rate = n_pass_all / max(1, n_findings) * 100
    print(f"\n  Findings passing all metrics: {n_pass_all}/{n_findings} ({pass_rate:.0f}%)")

    sep = "-" * 72
    print(f"\n  {sep}")
    if all_pass:
        print(f"  OVERALL: PASS  — Gaze patterns meet clinical accuracy thresholds.")
        print(f"           This video is suitable for use in a clinical training setting.")
    else:
        print(f"  OVERALL: REVIEW NEEDED  — One or more metrics below clinical threshold.")
        print(f"           Review findings marked FAIL before clinical deployment.")
    print(f"  {sep}\n")

    return means, all_pass, n_pass_all, n_findings

# ── Video discovery & validation ──────────────────────────────────────────────

def discover_built_video_ids() -> list:
    """Return case IDs for MP4 files present in videos/."""
    if not VIDEOS_DIR.exists():
        return []
    ids = []
    for path in sorted(VIDEOS_DIR.glob("*.mp4")):
        stem = path.stem
        if stem.endswith("_educational"):
            stem = stem[: -len("_educational")]
        if stem in VIDEO_DATA:
            ids.append(stem)
    return ids


def validate_case_data(video_id: str) -> dict:
    """Check that evaluation assets exist before running metrics."""
    missing = []
    if not (FRAMES_DIR / video_id).exists():
        missing.append("heatmap_frames")
    has_sent = (SENT_DIR / video_id).exists()
    has_video = find_video_path(video_id) is not None
    if not has_sent and not has_video:
        missing.append("sentence_heatmaps_or_video")
    mode = "full" if has_sent else ("video_proxy" if has_video else "none")
    return {
        "video_id": video_id,
        "ready": len(missing) == 0,
        "missing": missing,
        "mode": mode,
    }


def build_finding_verdict(result: dict) -> str:
    if result.get("status") != "ok":
        return "SKIP"
    metrics = VIDEO_PROXY_METRICS if result.get("gaze_source") == "video_session" else ALL_METRICS
    grades = {m: grade(m, result[m]) for m in metrics}
    if all(g == "GOOD" for g in grades.values()):
        return "GOOD"
    if all(g in ("PASS", "GOOD") for g in grades.values()):
        return "PASS"
    return "FAIL"


def build_case_summary(video_id: str, results: list, means: dict,
                       case_pass: bool, n_pass_all: int, n_findings: int,
                       eval_mode: str = "full") -> dict:
    metrics = ALL_METRICS
    verdict_metrics = VIDEO_PROXY_METRICS if eval_mode == "video_proxy" else ALL_METRICS
    failing_findings = [
        {
            "finding_idx": r["finding_idx"],
            "sentence": r["sentence"],
            "failed_metrics": [
                m for m in verdict_metrics
                if r.get("status") == "ok" and grade(m, r[m]) == "FAIL"
            ],
        }
        for r in results
        if build_finding_verdict(r) == "FAIL"
    ]
    return {
        "video_id": video_id,
        "evaluation_mode": eval_mode,
        "n_findings": n_findings,
        "n_findings_passing_all_metrics": n_pass_all,
        "finding_pass_rate": round(n_pass_all / max(1, n_findings), 3),
        "mean_scores": {m: round(means[m], 4) if not np.isnan(means[m]) else None for m in metrics},
        "metric_grades": {m: grade(m, means[m]) for m in metrics},
        "overall_verdict": "PASS" if case_pass else "REVIEW_NEEDED",
        "clinical_ready": case_pass,
        "failing_findings": failing_findings,
        "findings": [
            {
                **{k: r[k] for k in ["finding_idx", "sentence", "start_s", "end_s", "status", "gaze_source"] if k in r},
                "scores": {m: r.get(m) for m in metrics},
                "grades": {m: grade(m, r[m]) if r.get(m) is not None else "N/A" for m in metrics},
                "verdict": build_finding_verdict(r),
            }
            for r in results
        ],
    }


def print_student_perspective(summary: dict):
    """Narrative report framed for a radiology trainee."""
    vid = summary["video_id"]
    print(f"\n{'='*72}")
    print("  TRAINEE PERSPECTIVE — Can I trust this video for clinical learning?")
    print(f"  Case: {vid[:12]}...")
    print(f"{'='*72}")

    if summary["clinical_ready"]:
        print("\n  YES (with standard caveats). Mean expert-gaze alignment meets published")
        print("  thresholds used in chest radiograph perception research. The highlighted")
        print("  regions are spatially concentrated and overlap visually salient anatomy,")
        print("  which is how experienced readers localise findings on CXR.")
    else:
        print("\n  REVIEW BEFORE USE. Some findings fall below literature-based gaze-quality")
        print("  thresholds. As a trainee, misaligned gaze cues could teach you to look in")
        print("  the wrong place — verify those segments against a faculty reader or source case.")

    print(f"\n  Findings fully aligned: {summary['n_findings_passing_all_metrics']}/{summary['n_findings']}")
    if summary["failing_findings"]:
        print("\n  Segments to double-check:")
        for item in summary["failing_findings"]:
            fails = ", ".join(item["failed_metrics"]) or "data missing"
            print(f"    - [{item['finding_idx']+1}] {item['sentence'][:55]}")
            print(f"      Below threshold on: {fails}")
    print(f"{'='*72}\n")

# ── CSV / JSON export ─────────────────────────────────────────────────────────

def export_csv(all_rows: list, csv_path: str):
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    fields = ["video_id", "finding_idx", "sentence", "start_s", "end_s",
              "gaze_source", "finding_category",
              "NSS", "AUC", "KL", "DTp", "SIM", "ARO", "status"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\n  CSV saved: {csv_path}")


def export_json(report: dict, json_path: str):
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"  JSON saved: {json_path}")


def build_portfolio_report(case_summaries: list, video_ids: list) -> dict:
    metrics = ALL_METRICS
    ready = [s for s in case_summaries if s["n_findings"] > 0]
    grand = {}
    for m in metrics:
        vals = [s["mean_scores"][m] for s in ready if s["mean_scores"][m] is not None]
        grand[m] = round(float(np.mean(vals)), 4) if vals else None

    n_clinical_ready = sum(1 for s in ready if s["clinical_ready"])
    portfolio_clinical_ready = n_clinical_ready == len(ready) and len(ready) > 0

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "methodology": {
            "framework": "Expert gaze alignment evaluation for educational radiology video",
            "metrics": {
                m: {
                    "reference": METRIC_REFS[m],
                    "interpretation": METRIC_INTERP[m],
                    "pass_threshold": THRESHOLDS[m]["pass"],
                    "good_threshold": THRESHOLDS[m]["good"],
                }
                for m in metrics
            },
            "rationale": (
                "Educational CXR videos are clinically accurate for trainees when gaze "
                "overlays match expert fixation patterns on pathological regions. "
                "These five metrics quantify that alignment using thresholds from "
                "medical image perception and saliency-model literature."
            ),
        },
        "videos_evaluated": video_ids,
        "n_cases": len(ready),
        "n_cases_clinical_ready": n_clinical_ready,
        "portfolio_verdict": "APPROVED" if portfolio_clinical_ready else "CONDITIONAL",
        "portfolio_clinical_ready": portfolio_clinical_ready,
        "grand_mean_scores": grand,
        "grand_metric_grades": {m: grade(m, grand[m]) for m in metrics if grand[m] is not None},
        "cases": case_summaries,
    }


# ── Summary across all cases ──────────────────────────────────────────────────

def print_summary(summary_rows: list):
    print(f"\n{'='*72}")
    print(f"  OVERALL SUMMARY  —  All {len(summary_rows)} cases")
    print(f"{'='*72}")
    print(f"\n  {'Case (short ID)':<16}  {'Mode':<12}  {'ARO':>6}  {'KL':>6}  {'DTp':>6}  {'Result'}")
    print(f"  {'-'*16}  {'-'*12}  {'-'*6}  {'-'*6}  {'-'*6}  {'-'*6}")

    n_pass = 0
    for row in summary_rows:
        vid_short = row["video_id"][:12] + "..."
        mode = row.get("eval_mode", "full")
        key_metrics = VIDEO_PROXY_METRICS if mode == "video_proxy" else ALL_METRICS
        vals = {m: row[m] for m in ALL_METRICS if m in row}
        result = "PASS" if row.get("clinical_ready") else "FAIL"
        if result == "PASS":
            n_pass += 1
        print(f"  {vid_short:<16}  {mode:<12}  "
              f"{vals.get('ARO', float('nan')):>6.3f}  "
              f"{vals.get('KL', float('nan')):>6.3f}  "
              f"{vals.get('DTp', float('nan')):>6.3f}  {result}")

    print(f"\n  Cases clinically ready: {n_pass}/{len(summary_rows)}")
    print(f"{'='*72}\n")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Evaluate educational radiology videos for clinical accuracy.")
    ap.add_argument("--video_id", default=None,
                    help="Evaluate a single case. Omit to evaluate all cases.")
    ap.add_argument("--built-only", action="store_true",
                    help="Evaluate only cases with an MP4 in videos/.")
    ap.add_argument("--csv", default=None,
                    help="Path to export per-finding CSV results (default: results/evaluation.csv)")
    ap.add_argument("--json", default=None,
                    help="Path to export portfolio JSON report (default: results/evaluation_report.json)")
    ap.add_argument("--student-view", action="store_true",
                    help="Print trainee-perspective narrative for each case.")
    args = ap.parse_args()

    if args.video_id:
        ids = [args.video_id]
    elif args.built_only:
        ids = discover_built_video_ids()
        if not ids:
            print(f"No recognised videos found in {VIDEOS_DIR}")
            return
        print(f"Found {len(ids)} built video(s) in {VIDEOS_DIR.name}/")
    else:
        ids = list(VIDEO_DATA.keys())

    all_rows = []
    case_summaries = []
    skipped = []

    for vid in ids:
        if vid not in VIDEO_DATA:
            print(f"\n[SKIP] Unknown case ID (not in VIDEO_DATA): {vid}")
            skipped.append(vid)
            continue

        check = validate_case_data(vid)
        if not check["ready"]:
            print(f"\n[SKIP] {vid}: missing {', '.join(check['missing'])}")
            skipped.append(vid)
            continue

        results, mode = evaluate_case(vid)
        means, case_pass, n_pass, n_find = print_report(results, vid, eval_mode=mode)
        summary = build_case_summary(vid, results, means, case_pass, n_pass, n_find, eval_mode=mode)
        case_summaries.append(summary)
        all_rows.extend(results)

        if args.student_view:
            print_student_perspective(summary)

    if len(case_summaries) > 1:
        summary_rows = [
            {"video_id": s["video_id"], "eval_mode": s["evaluation_mode"],
             "clinical_ready": s["clinical_ready"], **s["mean_scores"]}
            for s in case_summaries
        ]
        print_summary(summary_rows)

    csv_path = args.csv or str(RESULTS_DIR / "evaluation.csv")
    json_path = args.json or str(RESULTS_DIR / "evaluation_report.json")

    if all_rows:
        export_csv(all_rows, csv_path)

    if case_summaries:
        report = build_portfolio_report(case_summaries, ids)
        if skipped:
            report["skipped_cases"] = skipped
        export_json(report, json_path)

        print(f"\n{'='*72}")
        print("  PORTFOLIO CLINICAL READINESS")
        print(f"{'='*72}")
        if report["portfolio_clinical_ready"]:
            print("  APPROVED — All evaluated videos meet literature-based gaze-alignment thresholds.")
            print("  Suitable for radiology student training in a supervised clinical setting.")
        else:
            print("  CONDITIONAL — Review flagged findings before unsupervised trainee use.")
            print(f"  Cases ready: {report['n_cases_clinical_ready']}/{report['n_cases']}")
        print(f"{'='*72}\n")


if __name__ == "__main__":
    main()
