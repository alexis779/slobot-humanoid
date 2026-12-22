"""Shared video overlay so Genesis and MuJoCo panels use the same type."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_BOLD = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
FONT_SMALL = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
HEADER_H = 80


def overlay(
    rgb: np.ndarray,
    sim_name: str,
    title: str,
    t: float,
    heading_deg: float,
    z: float,
    wz_error: float,
    bearing_deg: float,
    cross_track: bool = True,
) -> np.ndarray:
    image = Image.fromarray(np.ascontiguousarray(rgb))
    draw = ImageDraw.Draw(image)
    width, height = image.size
    draw.rectangle((0, 0, width, HEADER_H), fill=(0, 0, 0))
    draw.text(
        (10, 4),
        f"bearing {bearing_deg:.0f} deg    cross-track {'on' if cross_track else 'off'}",
        font=FONT_BOLD,
        fill=(255, 255, 255),
    )
    draw.text((10, 28), sim_name, font=FONT, fill=(255, 255, 255))
    draw.text(
        (10, 52),
        f"{title}    wz err {wz_error:+.2f} rad/s    hdg {heading_deg:.0f}    t {t:.1f}s    z {z:.2f}m",
        font=FONT_SMALL,
        fill=(230, 230, 230),
    )

    cx, cy, radius = width - 46, height - 46, 32
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=(20, 20, 20), outline=(230, 230, 230))
    bearing = math.radians(bearing_deg)
    commanded = (cx + radius * 0.7 * math.cos(bearing), cy - radius * 0.7 * math.sin(bearing))
    heading = math.radians(heading_deg)
    actual = (cx + radius * 0.7 * math.cos(heading), cy - radius * 0.7 * math.sin(heading))
    draw.line((cx, cy, commanded[0], commanded[1]), fill=(80, 220, 80), width=2)
    draw.line((cx, cy, actual[0], actual[1]), fill=(240, 240, 240), width=2)
    return np.asarray(image)
