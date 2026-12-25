# -*- coding: utf-8 -*-
"""
build_educational_videos.py
============================
Educational radiology video builder.

LEFT panel (512x512) — always:
  - Header bar: case ID, view, finding-progress dots, frame counter
  - Anatomical labels: Right/Left Lung, Heart, Hila, Costophrenic angles
  - Gaze-density legend (bottom-right corner)
  - Reading progress bar (bottom edge)

LEFT panel — during each finding pause:
  - Gaze crosshair circle drawn at hottest region of mean heatmap
  - Pause overlay: finding text, teaching pearl, countdown, audio bar

RIGHT panel (512x512) — during finding pause:
  - Mean gaze heatmap from sentence_heatmaps/
  - "What to look for" checklist (3 visual signs per finding)
  - Teaching pearl
  - Gaze colour scale bar

RIGHT panel — normal playback:
  - Dark placeholder explaining the layout

Final 5 seconds:
  - Case summary card (left) + heatmap thumbnail grid (right)

Output: videos/<id>_educational.mp4
Usage : python build_educational_videos.py [--video_id <id>]
"""

import argparse, os, subprocess, tempfile, textwrap
from pathlib import Path
import cv2, numpy as np
from gtts import gTTS
from pydub import AudioSegment
from PIL import Image, ImageDraw, ImageFont

# ── Paths & constants ─────────────────────────────────────────────────────────
BASE       = Path(__file__).parent
VIDEOS_DIR = BASE / "videos"
FRAMES_DIR = BASE / "heatmap_frames"
SENT_DIR   = BASE / "sentence_heatmaps"
FPS        = 30
PANEL      = 512
CANVAS_W   = PANEL * 2   # 1024
CANVAS_H   = PANEL       # 512

# ── Category colours ──────────────────────────────────────────────────────────
CAT_RGB = {
    'normal':   (34,  197,  94),
    'device':   (59,  130, 246),
    'opacity':  (249, 115,  22),
    'effusion': (168,  85, 247),
    'cardiac':  (239,  68,  68),
    'other':    (234, 179,   8),
}
CAT_KW = {
    'normal':   ['normal','clear','visualized','bones','soft tissue','included'],
    'device':   ['pacer','defibrillator','sternotomy','wire','catheter',
                 'port','lead','clip','prosthes','hardware','valve'],
    'opacity':  ['opacity','pneumonia','haziness','hazy','atelectasis',
                 'consolidation','infiltrate','congestion','edema'],
    'effusion': ['effusion','fluid','pleural','fissure'],
    'cardiac':  ['heart','cardiac','cardiomegaly','aortic','aorta',
                 'mediastinum','pulmonary vessel','vasculature'],
}
def categorise(s):
    sl = s.lower()
    for cat, kws in CAT_KW.items():
        if any(k in sl for k in kws):
            return cat, CAT_RGB[cat]
    return 'other', CAT_RGB['other']

# ── Teaching pearls ───────────────────────────────────────────────────────────
PEARLS = {
    'pneumonia':          'Look for lobar consolidation with air bronchograms; borders are often ill-defined.',
    'atelectasis':        'Volume loss shifts the trachea/fissure toward the affected side — check the silhouette sign.',
    'effusion':           'Costophrenic angle blunting requires >200 mL. Upright PA shows a meniscus sign.',
    'edema':              'Bat-wing perihilar haziness, Kerley B lines, and cephalization of vessels are classic.',
    'cardiomegaly':       'CT ratio >0.5 on PA. Causes: CHF, pericardial effusion, dilated cardiomyopathy.',
    'pneumothorax':       'Absent lung markings beyond a sharp pleural line. Always check the apices.',
    'opacity':            'Increased density — differential: consolidation, atelectasis, mass, or effusion.',
    'pacer':              'RA lead tip → SVC/RA junction; RV lead → apex; LV lead → coronary sinus.',
    'defibrillator':      'ICD leads are thicker than pacemaker leads due to the defibrillation coil.',
    'sternotomy':         'Intact symmetric wires expected post-sternotomy; asymmetry suggests dehiscence.',
    'catheter':           'Central line tip should sit at the cavoatrial junction, not inside the RA.',
    'aortic':             'Aortic knob >3 cm may indicate aneurysm; calcification marks atherosclerosis.',
    'pulmonary vasculat': 'Prominent vessels suggest pulmonary hypertension or a left-to-right shunt.',
    'haziness':           'Diffuse haziness: consider pulmonary oedema, infection, or poor inspiration.',
    'normal':             'A normal CXR does not exclude all pathology — always correlate clinically.',
    'clear':              'Clear lungs on CXR do not exclude early pneumonia or a small pneumothorax.',
    'bones':              'Assess ribs, clavicles, scapulae, vertebrae, and humeral heads systematically.',
    'fluid':              'Fluid in the minor fissure: horizontal line at the level of the 4th rib anteriorly.',
    'prosthes':           'Prosthetic valves appear as radiopaque rings; check position and paravalvular signs.',
    'hardware':           'Orthopaedic hardware is incidental — note any loosening or fracture.',
    'mediastinum':        'Widening >8 cm on PA: consider aortic dissection, lymphadenopathy, or mass.',
    'heart':              'Right heart border = RA; left border = LV + aortic knob + pulmonary artery.',
    'congestion':         'Pulmonary congestion: cephalization then perihilar haziness then Kerley B lines.',
    'infiltrate':         'Infiltrate is non-specific — specify consolidation, ground-glass, or interstitial.',
    'default':            'Systematic review: Airways, Bones, Cardiac, Diaphragm, Effusion, Fields.',
}
def get_pearl(sentence):
    sl = sentence.lower()
    for k, v in PEARLS.items():
        if k in sl:
            return v
    return PEARLS['default']

# ── Visual signs per finding ──────────────────────────────────────────────────
SIGNS = {
    'pneumonia':          ['Lobar/segmental consolidation', 'Air bronchograms present', 'Ill-defined opaque borders'],
    'atelectasis':        ['Opacity with volume loss', 'Trachea/fissure shifted toward lesion', 'Silhouette sign — border effaced'],
    'effusion':           ['Blunted costophrenic angle', 'Meniscus sign on upright PA', 'Opaque base, no air bronchograms'],
    'edema':              ['Bilateral perihilar bat-wing haziness', 'Kerley B lines at lung bases', 'Cephalization of vessels'],
    'cardiomegaly':       ['CT ratio > 0.5 on PA view', 'Left heart border displaced laterally', 'Loss of retrosternal space'],
    'pneumothorax':       ['Sharp pleural line visible', 'No lung markings beyond the line', 'Deep sulcus sign if supine'],
    'opacity':            ['Increased whiteness vs aerated lung', 'May obscure cardiac/diaphragm borders', 'Air bronchograms if consolidation'],
    'pacer':              ['Lead tip at RA/RV/coronary sinus', 'Wire trajectory from generator site', 'Generator in left chest wall'],
    'defibrillator':      ['Thicker leads than pacer (shock coil)', 'Larger generator than standard pacer', 'Lead positions same as pacer'],
    'sternotomy':         ['Midline sternal wires in pairs', 'Check symmetry of each wire pair', 'Any broken or missing wire?'],
    'catheter':           ['Tip at cavoatrial junction', 'Smooth trajectory from entry site', 'No kinking or right atrial entry'],
    'aortic':             ['Calcified aortic knob outline', 'Knob >3 cm warrants attention', 'Tortuous aortic contour'],
    'pulmonary vasculat': ['Prominent vessels beyond hilum', 'Cephalization: upper > lower vessels', 'Consider pulmonary hypertension'],
    'haziness':           ['Diffuse bilateral ground-glass', 'Vascular markings effaced', 'Exclude poor inspiration first'],
    'normal':             ['Sharp bilateral costophrenic angles', 'Clear lung fields throughout', 'Normal cardiac silhouette'],
    'clear':              ['No focal opacity anywhere', 'Vascular markings visible throughout', 'Sharp cardiac and diaphragm borders'],
    'fluid':              ['Horizontal line in minor fissure', 'Level of 4th rib anteriorly', 'Resolves after drainage'],
    'prosthes':           ['Radiopaque ring or disc shape', 'Confirm aortic vs mitral position', 'Paravalvular lucency = leak'],
    'hardware':           ['Metallic density at joint', 'Assess for loosening or fracture', 'Note soft tissue relationship'],
    'mediastinum':        ['Trachea midline?', 'Right paratracheal stripe <4 mm', 'Aortic knob clearly defined?'],
    'heart':              ['RA forms right border', 'LV + aortic knob forms left border', 'Assess all four cardiac borders'],
    'bones':              ['Rib cortex continuity', 'Vertebral body end-plates', 'Clavicle and scapula symmetry'],
    'congestion':         ['Cephalization of vessels (early)', 'Perihilar haziness (mid)', 'Kerley B lines at bases (late)'],
    'infiltrate':         ['Is it consolidation or ground-glass?', 'Lobar vs bilateral distribution', 'Air bronchograms present?'],
    'default':            ['Follow ABCDE systematic approach', 'Compare with prior imaging', 'Correlate with clinical history'],
}
def get_signs(sentence):
    sl = sentence.lower()
    for k, v in SIGNS.items():
        if k in sl:
            return v
    return SIGNS['default']

# ── Video data ────────────────────────────────────────────────────────────────
VIDEO_DATA = {
    '02b41933-ca4b4737-a90fecbe-227d7abf-ec5ddcca': [
        {'sentence':'Right lung not entirely included.',               'timestamp':[1.21,2.89]},
        {'sentence':'Visualized portions of the right lung are clear.','timestamp':[4.46,6.75]},
        {'sentence':'Left lung is clear.',                             'timestamp':[6.75,7.84]},
        {'sentence':'Normal heart and mediastinum.',                   'timestamp':[7.84,11.09]},
    ],
    '038b7f92-c1a46e11-057bf8a5-2b13ce28-b95de6bb': [
        {'sentence':'Normal heart and mediastinum.','timestamp':[3.01,3.88]},
        {'sentence':'Normal lungs.',               'timestamp':[3.88,6.31]},
    ],
    '2e91d8f4-8ed7f9cd-05e24f7f-782051c7-41b0859e': [
        {'sentence':'Pneumonia',                        'timestamp':[3.38,14.81]},
        {'sentence':'Prominent pulmonary vasculature.', 'timestamp':[18.18,19.74]},
        {'sentence':'Prominent heart.',                 'timestamp':[19.74,21.30]},
    ],
    '3886caca-be633d03-fc93f41c-7aea5d72-8097ccbf': [
        {'sentence':'Prominent heart.','timestamp':[0.83,1.87]},
        {'sentence':'Lung Opacity',    'timestamp':[3.53,5.61]},
        {'sentence':'Atelectasis',     'timestamp':[7.48,10.18]},
        {'sentence':'Effusion',        'timestamp':[10.18,13.29]},
        {'sentence':'Pneumothorax',    'timestamp':[16.82,18.27]},
    ],
    '527965ac-94636e2f-72b6537a-79c097b5-e702b31d': [
        {'sentence':'Left-sided cardiac pacer/defibrillator with leads projecting over the right atrium and ventricle and coronary sinus. Normal heart size.','timestamp':[2.19,5.11]},
        {'sentence':'Lungs are clear.','timestamp':[11.09,12.26]},
        {'sentence':'Effusion',        'timestamp':[12.26,13.71]},
    ],
    '76b2e6be-81f1258e-48f1530c-6a49fbc3-bf4d1f40': [
        {'sentence':'Normal heart and mediastinum.','timestamp':[2.70,6.59]},
    ],
    '80aad8eb-4d7606d7-7d32f321-3388a97f-a3bfd76f': [
        {'sentence':'Normal heart and mediastinum.','timestamp':[6.16,6.96]},
        {'sentence':'Atelectasis',                  'timestamp':[6.96,14.11]},
        {'sentence':'Effusion',                     'timestamp':[14.11,16.70]},
    ],
    '82f43a3b-f8b67cde-6ea58061-6f145d11-266b9f40': [
        {'sentence':'Normal heart and mediastinum.', 'timestamp':[3.98,5.39]},
        {'sentence':'The lungs are clear.',          'timestamp':[5.39,7.19]},
        {'sentence':'Effusion',                      'timestamp':[7.32,9.12]},
        {'sentence':'Bones and soft tissues normal.','timestamp':[9.12,12.07]},
    ],
    '91a45e29-dec09d3b-67e76f7f-bc7db2da-2a8e4e9f': [
        {'sentence':'Sternotomy wires.',                           'timestamp':[0.80,2.13]},
        {'sentence':'Cardiomegaly',                                'timestamp':[2.13,3.19]},
        {'sentence':'Lung Opacity',                                'timestamp':[3.19,6.11]},
        {'sentence':'Edema',                                       'timestamp':[6.11,7.97]},
        {'sentence':'Effusion',                                    'timestamp':[10.10,11.95]},
        {'sentence':'There is some fluid in the right minor fissure.','timestamp':[11.95,14.61]},
        {'sentence':'Aortic valve prosthesis.',                    'timestamp':[14.61,18.60]},
        {'sentence':'Prosthesis noted.',                           'timestamp':[18.60,21.25]},
    ],
    '928427f2-ea258174-1e7a326a-223e2d87-14e3a792': [
        {'sentence':'Left sided cardiac pacer with leads projecting over the right atrium and ventricle.','timestamp':[4.10,6.72]},
        {'sentence':'Prominent heart.',      'timestamp':[6.72,7.87]},
        {'sentence':'Aortic calcifications.','timestamp':[7.87,9.50]},
        {'sentence':'Lungs are clear.',      'timestamp':[12.45,14.42]},
    ],
    'a2a98c0f-4e042d9f-630ab121-c6f0c6d7-3fc7e1bf': [
        {'sentence':'Sternotomy wires.',                               'timestamp':[1.23,2.70]},
        {'sentence':'Cardiomegaly',                                    'timestamp':[2.70,4.41]},
        {'sentence':'Prominent pulmonary vasculature.',                'timestamp':[4.41,5.88]},
        {'sentence':'Small amount of fluid in the right minor fissure.','timestamp':[7.84,10.54]},
        {'sentence':'Edema',                                           'timestamp':[10.54,12.74]},
        {'sentence':'Left costrophrenic angle is not included.',       'timestamp':[12.74,16.66]},
        {'sentence':'Effusion',                                        'timestamp':[18.62,20.34]},
    ],
    'a5c51c89-89622969-5c075934-3d5ec461-d6e25a19': [
        {'sentence':'Normal heart and mediastinum.','timestamp':[2.26,3.38]},
        {'sentence':'Normal lungs.',               'timestamp':[3.38,5.90]},
    ],
    'bbf0b766-1ff7deb3-006c094c-f431c601-328f69b1': [
        {'sentence':'Cardiomegaly',                                                           'timestamp':[1.50,2.41]},
        {'sentence':'Right sided dual-lumen catheter with its tips at the cavoatrial junction.','timestamp':[2.41,7.82]},
        {'sentence':'Atelectasis',                    'timestamp':[8.72,12.03]},
        {'sentence':'Lung Opacity',                   'timestamp':[13.83,15.94]},
        {'sentence':'Could represent early infiltrate.','timestamp':[15.94,18.05]},
        {'sentence':'Mild congestion is suspected.',  'timestamp':[18.05,20.45]},
        {'sentence':'Effusion',                       'timestamp':[20.45,22.86]},
        {'sentence':'Right humeral fixation hardware.','timestamp':[26.47,28.27]},
    ],
    'c3a8a376-a4621465-bb65ba5d-d8dd3daa-e3e005eb': [
        {'sentence':'Normal heart and mediastinum.','timestamp':[2.47,3.30]},
        {'sentence':'Atelectasis',                 'timestamp':[3.30,8.60]},
    ],
    'f79f46d3-74a520f1-3039fa3d-eef50e3d-a5ad3e59': [
        {'sentence':'Bones and soft tissues are normal.','timestamp':[3.07,5.27]},
        {'sentence':'Normal mediastinum.',              'timestamp':[5.27,6.44]},
        {'sentence':'The lungs are clear.',             'timestamp':[6.44,10.69]},
    ],
    '5dcc63b5-8adb28b9-2d439843-cfa4d608-d49b24f5': [
        {'sentence':'Tortuous aorta.',                               'timestamp':[1.92,3.12]},
        {'sentence':'Scoliosis.',                                    'timestamp':[3.12,5.05]},
        {'sentence':'Cardiomegaly',                                  'timestamp':[5.05,5.77]},
        {'sentence':'Lung Opacity',                                  'timestamp':[6.97,7.93]},
        {'sentence':'Effusion',                                      'timestamp':[7.93,11.53]},
        {'sentence':'Edema',                                         'timestamp':[11.77,14.66]},
        {'sentence':'Prominent breast shadows are also possible.',   'timestamp':[18.02,19.46]},
    ],
    'dba44634-aaacc2cf-bb2d29ac-6c5b1c34-9bd61e6e': [
        {'sentence':'Prominent heart.',                                           'timestamp':[2.59,3.74]},
        {'sentence':'Lung Opacity',                                               'timestamp':[3.74,12.08]},
        {'sentence':'Pneumonia',                                                  'timestamp':[12.08,14.95]},
        {'sentence':'Effusion',                                                   'timestamp':[18.12,21.57]},
        {'sentence':'The right lung base is elevated with respect to the left.', 'timestamp':[21.57,23.87]},
        {'sentence':'Lungs appear hyper-inflated.',                               'timestamp':[24.44,25.59]},
    ],
}

# ── Low-level helpers ─────────────────────────────────────────────────────────
def load_font(size):
    for p in ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf",
              "C:/Windows/Fonts/calibrib.ttf", "C:/Windows/Fonts/segoeui.ttf"]:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()

def semi_rect(pil_img, xy, rgba):
    ov = Image.new('RGBA', pil_img.size, (0, 0, 0, 0))
    ImageDraw.Draw(ov).rectangle(xy, fill=rgba)
    return Image.alpha_composite(pil_img.convert('RGBA'), ov).convert('RGB')

def ms_int(s):
    return int(s * 1000)

def generate_tts(text, path):
    gTTS(text=text, lang='en', slow=False).save(path)

def tts_ms(path):
    return len(AudioSegment.from_mp3(path))

def load_sentence_heatmap(video_id, sentence_idx):
    folder = SENT_DIR / video_id
    if not folder.exists():
        return None
    for p in sorted(folder.glob("*.png")):
        prefix = p.stem.split('_')[0]
        if prefix.isdigit() and int(prefix) == sentence_idx:
            img = cv2.imread(str(p))
            if img is not None:
                return cv2.resize(img, (PANEL, PANEL))
    return None

# ── Gaze crosshair ────────────────────────────────────────────────────────────
def find_hot_region(hm_bgr):
    """Return (cx_norm, cy_norm, r_norm) of the hottest gaze blob."""
    if hm_bgr is None:
        return 0.5, 0.5, 0.08
    red = hm_bgr[:, :, 2].astype(np.float32)
    blurred = cv2.GaussianBlur(red, (31, 31), 0)
    _, max_val, _, max_loc = cv2.minMaxLoc(blurred)
    h, w = hm_bgr.shape[:2]
    cx = max_loc[0] / w
    cy = max_loc[1] / h
    if max_val > 0:
        area = float((blurred > max_val * 0.70).sum())
        r = (area / 3.14159) ** 0.5 / max(w, h)
    else:
        r = 0.08
    return cx, cy, max(0.04, min(r, 0.22))

def draw_gaze_crosshair(frame_bgr, hm_bgr, sentence, rgb_col):
    """Draw an annotated crosshair at the hottest gaze region."""
    img = frame_bgr.copy()
    h, w = img.shape[:2]
    hm_scaled = cv2.resize(hm_bgr, (w, h)) if hm_bgr is not None else None
    cx_n, cy_n, r_n = find_hot_region(hm_scaled)
    cx = int(cx_n * w)
    cy = int(cy_n * h)
    r  = max(18, min(int(r_n * min(w, h)), int(min(w, h) * 0.20)))
    bgr = (int(rgb_col[2]), int(rgb_col[1]), int(rgb_col[0]))

    # Glow ring + main circle
    cv2.circle(img, (cx, cy), r + 8, bgr, 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), r,     bgr, 2, cv2.LINE_AA)

    # Crosshair arms
    arm = int(r * 0.7)
    cv2.line(img, (cx - r - arm, cy), (cx - r + 2, cy), bgr, 2, cv2.LINE_AA)
    cv2.line(img, (cx + r - 2,   cy), (cx + r + arm, cy), bgr, 2, cv2.LINE_AA)
    cv2.line(img, (cx, cy - r - arm), (cx, cy - r + 2), bgr, 2, cv2.LINE_AA)
    cv2.line(img, (cx, cy + r - 2),   (cx, cy + r + arm), bgr, 2, cv2.LINE_AA)

    # "GAZE FOCUS" label above circle
    fs = max(0.28, w / 1800)
    th = max(1, int(w / 420))
    lbl_y = max(cy - r - 14, 18)
    for ddx, ddy in [(-1, -1), (1, 1)]:
        cv2.putText(img, 'GAZE FOCUS', (cx - 40 + ddx, lbl_y + ddy),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 1, cv2.LINE_AA)
    cv2.putText(img, 'GAZE FOCUS', (cx - 40, lbl_y),
                cv2.FONT_HERSHEY_SIMPLEX, fs, bgr, th, cv2.LINE_AA)

    # Short finding label beside circle
    label = sentence[:22] + '...' if len(sentence) > 24 else sentence
    ax = cx + r + arm + 8
    if ax + 170 > w:
        ax = max(4, cx - r - arm - 8 - 160)
    for ddx, ddy in [(-1, -1), (1, 1)]:
        cv2.putText(img, label, (ax + ddx, cy + 5 + ddy),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 1, cv2.LINE_AA)
    cv2.putText(img, label, (ax, cy + 5),
                cv2.FONT_HERSHEY_SIMPLEX, fs, bgr, th, cv2.LINE_AA)
    return img

# ── Frame decorators ──────────────────────────────────────────────────────────
def add_header(pil, vid_id, finding_idx, n_findings, frame_idx, n_frames):
    w, h = pil.size
    bh = int(h * 0.058)
    pil = semi_rect(pil, [(0, 0), (w, bh)], (5, 15, 40, 225))
    d = ImageDraw.Draw(pil)
    fs = load_font(max(10, int(h * 0.022)))
    m = int(w * 0.02)
    d.text((m, int(bh * 0.12)), f"Case: {vid_id[:8]}...  |  Chest X-Ray  |  PA View",
           font=fs, fill=(200, 220, 255))
    dr = max(4, int(h * 0.008)); sp = dr * 3
    x0 = w // 2 - (n_findings * sp) // 2; cy = bh // 2
    for i in range(n_findings):
        cx = x0 + i * sp
        col = (80, 200, 80) if i < finding_idx else (255, 255, 255) if i == finding_idx else (70, 70, 100)
        d.ellipse([(cx - dr, cy - dr), (cx + dr, cy + dr)], fill=col)
    txt = f"Frame {frame_idx+1}/{n_frames}"
    bb = d.textbbox((0, 0), txt, font=fs)
    d.text((w - m - (bb[2] - bb[0]), int(bh * 0.12)), txt, font=fs, fill=(160, 180, 210))
    return pil

def add_anatomy_labels(pil):
    w, h = pil.size
    d = ImageDraw.Draw(pil)
    f = load_font(max(9, int(h * 0.019)))
    hdr = int(h * 0.058); uh = h - hdr
    for xf, yf, txt in [
        (0.18, 0.22, "Right\nLung"), (0.82, 0.22, "Left\nLung"),
        (0.50, 0.36, "Heart /\nMediastinum"),
        (0.18, 0.70, "R. Costophrenic\nAngle"), (0.82, 0.70, "L. Costophrenic\nAngle"),
        (0.30, 0.46, "R. Hilum"), (0.70, 0.46, "L. Hilum"),
    ]:
        px, py = int(xf * w), hdr + int(yf * uh)
        for dx, dy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
            d.text((px + dx, py + dy), txt, font=f, fill=(0, 0, 0), anchor="mm")
        d.text((px, py), txt, font=f, fill=(170, 215, 255), anchor="mm")
    return pil

def add_heatmap_legend(pil):
    w, h = pil.size
    lw = int(w * 0.22); m = int(w * 0.02)
    x0 = w - lw - m; y0 = h - int(h * 0.11)
    pil = semi_rect(pil, [(x0 - 6, y0 - 6), (w - m // 2, h - m // 2)], (5, 15, 40, 195))
    d = ImageDraw.Draw(pil)
    f = load_font(max(9, int(h * 0.018)))
    d.text((x0, y0), "Gaze Density", font=f, fill=(200, 220, 255))
    by = y0 + int(h * 0.026); bh2 = int(h * 0.018)
    cols = [(0,0,200),(0,150,255),(0,220,100),(220,220,0),(255,80,0),(200,0,0)]
    sw = lw // len(cols)
    for i, c in enumerate(cols):
        d.rectangle([(x0 + i*sw, by), (x0 + (i+1)*sw, by + bh2)], fill=c)
    d.rectangle([(x0, by), (x0 + lw, by + bh2)], outline=(180, 180, 180), width=1)
    ly = by + bh2 + 3
    d.text((x0, ly), "Low", font=f, fill=(150, 200, 255))
    bb = d.textbbox((0, 0), "High", font=f)
    d.text((x0 + lw - (bb[2]-bb[0]), ly), "High", font=f, fill=(255, 120, 80))
    return pil

def add_progress_bar(pil, frame_idx, n_frames):
    w, h = pil.size
    d = ImageDraw.Draw(pil)
    f = load_font(max(9, int(h * 0.020)))
    m = int(w * 0.02)
    d.text((m, h - int(h * 0.042)), "Reading...", font=f, fill=(140, 200, 140))
    by = h - int(h * 0.009)
    prog = int(w * frame_idx / max(1, n_frames - 1))
    d.rectangle([(0, by), (w, h)], fill=(25, 30, 50))
    d.rectangle([(0, by), (prog, h)], fill=(70, 160, 70))
    return pil

# ── Right panel ───────────────────────────────────────────────────────────────
def make_right_panel(hm_bgr, sentence, pearl):
    """512x512 panel: heatmap + what-to-look-for checklist + pearl + scale bar."""
    base = cv2.resize(hm_bgr, (PANEL, PANEL)) if hm_bgr is not None else np.zeros((PANEL, PANEL, 3), np.uint8)
    pil = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
    _, rgb = categorise(sentence)

    # Header
    hh = int(PANEL * 0.070)
    pil = semi_rect(pil, [(0, 0), (PANEL, hh)], (5, 15, 40, 240))
    d = ImageDraw.Draw(pil)
    d.text((int(PANEL*0.03), int(hh*0.12)),
           "MEAN GAZE HEATMAP - radiologist attention",
           font=load_font(max(10, int(PANEL*0.022))), fill=(200, 230, 255))

    # Finding label
    ly = hh + 4
    wrapped = textwrap.fill(sentence, width=40)
    lh = int(PANEL*0.026) * (wrapped.count('\n')+1) + 8
    pil = semi_rect(pil, [(0, ly), (PANEL, ly + lh)], (5, 15, 40, 185))
    d = ImageDraw.Draw(pil)
    d.text((int(PANEL*0.03), ly + 3), wrapped,
           font=load_font(max(9, int(PANEL*0.021))), fill=(255, 250, 160))

    # "What to look for" section
    signs = get_signs(sentence)
    cy = PANEL - int(PANEL * 0.40)
    pil = semi_rect(pil, [(0, cy - 4), (PANEL, PANEL - int(PANEL*0.048))], (5, 10, 30, 215))
    d = ImageDraw.Draw(pil)
    fc = load_font(max(9, int(PANEL*0.022)))
    fx = load_font(max(8, int(PANEL*0.017)))
    d.text((int(PANEL*0.03), cy), "WHAT TO LOOK FOR:", font=fc,
           fill=(rgb[0], rgb[1], rgb[2]))
    y = cy + int(PANEL * 0.032)
    for sign in signs[:3]:
        ws = textwrap.fill(sign, width=44)
        d.ellipse([(int(PANEL*0.03), y+5), (int(PANEL*0.03)+7, y+12)],
                  fill=(rgb[0], rgb[1], rgb[2]))
        d.text((int(PANEL*0.09), y), ws, font=fx, fill=(220, 235, 220))
        y += int(PANEL*0.025) * (ws.count('\n')+1) + 4

    # Pearl
    y += 4
    pw = textwrap.fill(f"[!] {pearl}", width=46)
    d.text((int(PANEL*0.03), y), pw, font=fx, fill=(180, 200, 180))

    # Colour scale
    bar_y = PANEL - int(PANEL * 0.042)
    bh2   = int(PANEL * 0.022)
    pil = semi_rect(pil, [(0, bar_y - 3), (PANEL, PANEL)], (5, 15, 40, 215))
    d = ImageDraw.Draw(pil)
    fxs = load_font(max(8, int(PANEL*0.016)))
    grad = [(0,0,200),(0,150,255),(0,220,100),(220,220,0),(255,80,0),(200,0,0)]
    seg = PANEL // len(grad)
    for i, c in enumerate(grad):
        d.rectangle([(i*seg, bar_y), ((i+1)*seg, bar_y+bh2)], fill=c)
    d.text((2, bar_y+bh2+2), "Low gaze", font=fxs, fill=(150,200,255))
    bb = d.textbbox((0,0),"High gaze",font=fxs)
    d.text((PANEL-(bb[2]-bb[0])-2, bar_y+bh2+2), "High gaze", font=fxs, fill=(255,120,80))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def make_right_placeholder():
    """Right panel during normal playback."""
    right = np.full((PANEL, PANEL, 3), 15, dtype=np.uint8)
    pil = Image.fromarray(cv2.cvtColor(right, cv2.COLOR_BGR2RGB))
    hh = int(PANEL * 0.075)
    pil = semi_rect(pil, [(0, 0), (PANEL, hh)], (5, 15, 40, 230))
    d = ImageDraw.Draw(pil)
    fh = load_font(max(10, int(PANEL*0.024)))
    fx = load_font(max(9,  int(PANEL*0.019)))
    d.text((int(PANEL*0.03), int(hh*0.10)),
           "MEAN GAZE HEATMAP",
           font=fh, fill=(120, 140, 170))
    d.text((int(PANEL*0.03), int(PANEL*0.16)),
           "The mean gaze heatmap appears here\nwhen a finding is narrated,\n"
           "showing where the radiologist\nfocused their attention.",
           font=fx, fill=(85, 105, 135))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def side_by_side(left, right):
    """Concatenate two PANEL×PANEL BGR arrays → CANVAS_W×CANVAS_H."""
    return np.concatenate([cv2.resize(left, (PANEL, PANEL)),
                           cv2.resize(right,(PANEL, PANEL))], axis=1)

# ── Pause overlay (left panel) ────────────────────────────────────────────────
def draw_pause_overlay(frame_bgr, sentence, pearl, cat, rgb_col,
                       finding_idx, n_findings, frame_idx, n_frames,
                       elapsed_ms, total_ms):
    h, w = frame_bgr.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    ph = int(h * 0.38); py = h - ph
    pil = semi_rect(pil, [(0, py), (w, h)], (8, 12, 35, 218))
    bw = int(w * 0.009)
    ov2 = Image.new('RGBA', pil.size, (0, 0, 0, 0))
    ImageDraw.Draw(ov2).rectangle([(0, py), (bw, h)], fill=(*rgb_col, 255))
    pil = Image.alpha_composite(pil.convert('RGBA'), ov2).convert('RGB')
    d = ImageDraw.Draw(pil)
    m = int(w * 0.03); x0 = bw + m
    ft = load_font(max(11, int(h*0.026)))
    ff = load_font(max(14, int(h*0.036)))
    fp = load_font(max(10, int(h*0.022)))
    fs = load_font(max(9,  int(h*0.019)))
    y = py + int(h * 0.012)

    d.text((x0, y), "PAUSED - RADIOLOGIST FINDING", font=ft, fill=(190, 200, 230))
    secs_left = max(0, (total_ms - elapsed_ms) / 1000)
    cd = f"Resuming in {secs_left:.1f}s"
    bb = d.textbbox((0, 0), cd, font=fs)
    d.text((w - m - (bb[2]-bb[0]), y+2), cd, font=fs, fill=(160, 160, 180))
    y += int(h * 0.036)
    d.line([(x0, y), (w-m, y)], fill=rgb_col, width=2)
    y += int(h * 0.012)

    # Finding text
    wch = max(28, int(w / (ff.size * 0.58)))
    wf = textwrap.fill(sentence, width=wch)
    d.text((x0, y), wf, font=ff, fill=(255, 255, 255))
    y += int(h*0.040) * (wf.count('\n')+1) + int(h*0.008)

    # Pearl
    wpw = max(40, int(w / (fp.size * 0.56)))
    wp = textwrap.fill(f"[!] {pearl}", width=wpw)
    d.text((x0, y), wp, font=fp, fill=(200, 230, 200))
    y += int(h*0.026) * (wp.count('\n')+1) + int(h*0.006)

    # Badge + counter + audio bar
    badge = f"  {cat.upper()}  "
    bw2 = int(len(badge) * fs.size * 0.62) + 10
    bh2 = int(h * 0.030)
    d.rounded_rectangle([(x0, y), (x0+bw2, y+bh2)], radius=4, fill=rgb_col)
    d.text((x0+5, y+2), badge.strip(), font=fs, fill=(255, 255, 255))
    fc_txt = f"Finding {finding_idx+1}/{n_findings}  |  Frame {frame_idx+1}/{n_frames}"
    d.text((x0+bw2+m, y+2), fc_txt, font=fs, fill=(160, 170, 190))
    bar_r = w - m; bar_l = bar_r - int(w * 0.26)
    bt = y+4; bb2 = y+bh2-4
    fw = int((bar_r-bar_l) * min(1.0, elapsed_ms/max(1, total_ms)))
    d.rounded_rectangle([(bar_l, bt), (bar_r, bb2)], radius=3, fill=(50, 55, 80))
    if fw > 0:
        d.rounded_rectangle([(bar_l, bt), (bar_l+fw, bb2)], radius=3, fill=rgb_col)
    pct = int(100 * elapsed_ms / max(1, total_ms))
    pb = d.textbbox((0, 0), f"{pct}%", font=fs)
    d.text((bar_l-(pb[2]-pb[0])-6, y+2), f"{pct}%", font=fs, fill=(170, 170, 190))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ── Summary card ──────────────────────────────────────────────────────────────
def draw_summary_card(last_frame, sentences, vid_id):
    h, w = last_frame.shape[:2]
    dark = (last_frame.astype(np.float32) * 0.22).astype(np.uint8)
    pil = Image.fromarray(cv2.cvtColor(dark, cv2.COLOR_BGR2RGB))
    pil = semi_rect(pil, [(int(w*0.04),int(h*0.05)),(int(w*0.96),int(h*0.95))], (8,15,45,232))
    d = ImageDraw.Draw(pil)
    fh = load_font(max(14, int(h*0.038)))
    fm = load_font(max(11, int(h*0.025)))
    fs = load_font(max(9,  int(h*0.019)))
    m = int(w*0.07); y = int(h*0.09)
    d.text((m, y), "CASE SUMMARY", font=fh, fill=(220, 235, 255))
    d.text((m, y+int(h*0.042)), f"Case: {vid_id[:8]}...  |  Chest X-Ray PA",
           font=fs, fill=(150, 170, 200))
    y += int(h*0.095)
    d.line([(m, y), (w-m, y)], fill=(80, 100, 160), width=2)
    y += int(h*0.016)
    for item in sentences:
        cat, rgb = categorise(item['sentence'])
        badge = f" {cat.upper()} "
        bw2 = int(len(badge)*fs.size*0.62)+8; bh2 = int(h*0.027)
        d.rounded_rectangle([(m, y), (m+bw2, y+bh2)], radius=3, fill=rgb)
        d.text((m+4, y+2), badge.strip(), font=fs, fill=(255, 255, 255))
        d.text((m+bw2+int(w*0.02), y+2), item['sentence'], font=fm, fill=(230, 240, 255))
        y += int(h*0.040)
        if y > int(h*0.88):
            break
    d.text((m, int(h*0.90)), "Heatmap: blue=low gaze → red=high gaze  |  Crosshair marks peak radiologist attention",
           font=fs, fill=(120, 145, 175))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

# ── Core builder ──────────────────────────────────────────────────────────────
def build_video(video_id):
    frames_folder = FRAMES_DIR / video_id
    out_path      = VIDEOS_DIR / f"{video_id}_educational.mp4"
    sentences     = VIDEO_DATA.get(video_id)
    if not sentences:
        print(f"  [SKIP] No data for {video_id}"); return
    frame_files = sorted(frames_folder.glob("*_frame.png"),
                         key=lambda p: int(p.stem.split('_')[0]))
    if not frame_files:
        print(f"  [SKIP] No frames in {frames_folder}"); return

    n_frames = len(frame_files)
    print(f"\n{'='*60}\nBuilding: {video_id}\n  Frames: {n_frames}")
    src = []
    for fp in frame_files:
        img = cv2.imread(str(fp))
        src.append(img if img is not None else np.zeros((PANEL,PANEL,3),np.uint8))

    placeholder_right = make_right_placeholder()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # Step 1: TTS
        clips = []
        for i, item in enumerate(sentences):
            mp3 = str(tmp / f"tts_{i}.mp3")
            label = item['sentence'][:60]
            print(f"  TTS [{i+1}/{len(sentences)}]: {label}")
            generate_tts(item['sentence'], mp3)
            clips.append({**item, 'mp3': mp3, 'dur_ms': tts_ms(mp3)})

        clip_by_sec  = {int(c['timestamp'][0]): c for c in clips}
        n_findings   = len(clips)
        out_frames   = []
        audio_events = []
        out_ms       = 0
        finding_idx  = 0

        def annotate_normal(bgr, fidx):
            pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            pil = add_header(pil, video_id, finding_idx, n_findings, fidx, n_frames)
            pil = add_anatomy_labels(pil)
            pil = add_heatmap_legend(pil)
            pil = add_progress_bar(pil, fidx, n_frames)
            left = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            return side_by_side(left, placeholder_right)

        # Step 2: Build frame sequence
        for fi, frame_bgr in enumerate(src):
            clip = clip_by_sec.get(fi)
            if clip is None:
                for _ in range(FPS):
                    out_frames.append(annotate_normal(frame_bgr, fi))
                out_ms += 1000
            else:
                sub_ms = max(0, min(ms_int(clip['timestamp'][0]) - fi*1000, 1000))
                for _ in range(int(FPS * sub_ms / 1000)):
                    out_frames.append(annotate_normal(frame_bgr, fi))
                out_ms += sub_ms

                tts_dur  = clip['dur_ms']
                cat, rgb = categorise(clip['sentence'])
                pearl    = get_pearl(clip['sentence'])
                freeze_n = int(FPS * tts_dur / 1000) + 2
                audio_events.append((out_ms, clip['mp3']))

                # Load sentence heatmap once
                hm = load_sentence_heatmap(video_id, finding_idx)
                right_panel = make_right_panel(hm, clip['sentence'], pearl)

                for fj in range(freeze_n):
                    elapsed = int(fj * 1000 / FPS)
                    # Left: header + legend + gaze crosshair + pause overlay
                    pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                    pil = add_header(pil, video_id, finding_idx, n_findings, fi, n_frames)
                    pil = add_heatmap_legend(pil)
                    base = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
                    base = cv2.resize(base, (PANEL, PANEL))
                    # Gaze crosshair pointing to hottest region
                    base = draw_gaze_crosshair(base, hm, clip['sentence'], rgb)
                    # Pause overlay on top
                    left = draw_pause_overlay(base, clip['sentence'], pearl, cat, rgb,
                                              finding_idx, n_findings, fi, n_frames,
                                              elapsed, tts_dur)
                    out_frames.append(side_by_side(left, right_panel))
                out_ms += tts_dur
                finding_idx += 1

                rem_ms = 1000 - sub_ms
                for _ in range(int(FPS * rem_ms / 1000)):
                    out_frames.append(annotate_normal(frame_bgr, fi))
                out_ms += rem_ms

        # Step 3: Summary card (5 s)
        summary_left  = draw_summary_card(src[-1].copy(), sentences, video_id)
        summary_left  = cv2.resize(summary_left, (PANEL, PANEL))
        # Right: thumbnail grid of all heatmaps
        summary_right = np.full((PANEL, PANEL, 3), 10, dtype=np.uint8)
        pil_sr = Image.fromarray(cv2.cvtColor(summary_right, cv2.COLOR_BGR2RGB))
        hh2 = int(PANEL * 0.075)
        pil_sr = semi_rect(pil_sr, [(0,0),(PANEL,hh2)], (5,15,40,230))
        d_sr = ImageDraw.Draw(pil_sr)
        d_sr.text((int(PANEL*0.03), int(PANEL*0.013)), "SENTENCE GAZE HEATMAPS",
                  font=load_font(max(10,int(PANEL*0.024))), fill=(200,230,255))
        thumb = int(PANEL * 0.44)
        for si, item in enumerate(sentences[:8]):
            hmt = load_sentence_heatmap(video_id, si)
            t_img = cv2.resize(hmt, (thumb,thumb)) if hmt is not None else np.zeros((thumb,thumb,3),np.uint8)
            t_pil = Image.fromarray(cv2.cvtColor(t_img, cv2.COLOR_BGR2RGB))
            ld = ImageDraw.Draw(t_pil)
            ld.text((3,3), f"{si+1}. {item['sentence'][:20]}",
                    font=load_font(max(7,int(thumb*0.060))), fill=(255,255,200))
            row, col = divmod(si, 2)
            tx = col * thumb; ty = hh2 + row * thumb
            if ty + thumb <= PANEL:
                pil_sr.paste(t_pil, (tx, ty))
        summary_right = cv2.cvtColor(np.array(pil_sr), cv2.COLOR_RGB2BGR)
        summary_frame = side_by_side(summary_left, summary_right)
        for _ in range(FPS * 5):
            out_frames.append(summary_frame)
        out_ms += 5000

        # Step 4: Write raw video
        raw = str(tmp / "raw.mp4")
        writer = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*'mp4v'),
                                 FPS, (CANVAS_W, CANVAS_H))
        print(f"  Writing {len(out_frames)} frames...")
        for f in out_frames:
            writer.write(f)
        writer.release()

        # Step 5: Build audio track
        track = AudioSegment.silent(duration=out_ms + 500)
        for pos, mp3 in audio_events:
            track = track.overlay(AudioSegment.from_mp3(mp3), position=int(pos))
        wav = str(tmp / "audio.wav")
        track.export(wav, format="wav")

        # Step 6: Merge
        cmd = ["ffmpeg", "-y", "-i", raw, "-i", wav,
               "-map", "0:v:0", "-map", "1:a:0",
               "-c:v", "libx264", "-preset", "fast", "-crf", "18",
               "-c:a", "aac", "-b:a", "128k", "-shortest", str(out_path)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"  [ffmpeg ERROR]\n{r.stderr[-400:]}")
        else:
            print(f"  Done: {out_path.name}  ({out_path.stat().st_size/1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_id", default=None)
    args = ap.parse_args()
    ids = [args.video_id] if args.video_id else list(VIDEO_DATA.keys())
    for vid in ids:
        build_video(vid)
    print("\nAll done.")

if __name__ == "__main__":
    main()
