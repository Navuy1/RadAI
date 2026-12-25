# -*- coding: utf-8 -*-
"""
Caption styling to match the reference video format.

Layout:
  - Top-left: raw label in bold cyan, fontsize=32, no box
  - Bottom: solid black bar, white educational text word-wrapped inside it
  - Output fps: 30
"""

import textwrap

# ── Constants ─────────────────────────────────────────────────────────────────
FPS          = 30
BAR_HEIGHT   = 80    # px — solid black bar at the bottom
LABEL_SIZE   = 32    # top-left cyan label
BODY_SIZE    = 18    # bottom bar text
CHARS_PER_LINE = 48  # wrap width for bottom text


def _esc(t):
    """Escape text for ffmpeg drawtext."""
    return (t.replace("\\", "\\\\")
             .replace("'",  "")        # drop apostrophes — safest for drawtext
             .replace(":",  "\\:")
             .replace(",",  "\\,")
             .replace("[",  "\\[")
             .replace("]",  "\\]"))


def build_filter(clips, video_h=512):
    """
    Build an ffmpeg -vf filter string for one video.

    clips: list of dicts with keys:
        label      - raw radiologist label (shown top-left in cyan)
        body       - educational sentence (shown in bottom bar, wrapped)
        t_in       - float, seconds when this clip starts
        t_out      - float, seconds when this clip ends

    Returns a single filter string to pass to ffmpeg -vf.
    """
    parts = []

    for clip in clips:
        t_in  = clip["t_in"]
        t_out = clip["t_out"]
        enable = f"between(t,{t_in:.3f},{t_out:.3f})"

        # ── Bottom black bar ──────────────────────────────────────────────────
        bar_y = video_h - BAR_HEIGHT
        parts.append(
            f"drawbox=x=0:y={bar_y}:w=iw:h={BAR_HEIGHT}"
            f":color=black@1.0:t=fill"
            f":enable='{enable}'"
        )

        # ── Bottom text (word-wrapped, white, left-aligned) ───────────────────
        lines = textwrap.wrap(clip["body"], width=CHARS_PER_LINE)
        line_height = BODY_SIZE + 4   # px between lines
        for i, line in enumerate(lines[:3]):   # max 3 lines to fit the bar
            y = bar_y + 8 + i * line_height
            parts.append(
                f"drawtext=text='{_esc(line)}'"
                f":fontsize={BODY_SIZE}:fontcolor=white"
                f":x=10:y={y}"
                f":enable='{enable}'"
            )

        # ── Top-left label (cyan, bold via shadow) ────────────────────────────
        parts.append(
            f"drawtext=text='{_esc(clip['label'])}'"
            f":fontsize={LABEL_SIZE}:fontcolor=cyan"
            f":x=10:y=8"
            f":enable='{enable}'"
        )

    return ",".join(parts)
