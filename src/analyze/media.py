import sys
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import numpy as np

from analyze.gamut import D65, GAMUT_709, GAMUT_P3, GAMUT_2020
from i18n.i18n import _


def get_subprocess_options():
    """Return (startupinfo, env) for running ffmpeg/ffprobe"""
    # Hide console window on Windows (STARTUPINFO only exists there)
    startupinfo = None
    if sys.platform == "win32":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

    # PyInstaller points LD_LIBRARY_PATH at its bundled libs, which breaks system ffmpeg/ffprobe
    env = None
    if getattr(sys, 'frozen', False) and 'LD_LIBRARY_PATH' in os.environ:
        env = os.environ.copy()
        orig = env.pop('LD_LIBRARY_PATH_ORIG', None)
        if orig is None:
            env.pop('LD_LIBRARY_PATH')
        else:
            env['LD_LIBRARY_PATH'] = orig

    return startupinfo, env


def detect_crop(v_path, width, height, duration, startupinfo, env):
    """Return the active picture area (w, h, x, y) excluding letterboxes, or None if there are none"""
    SAMPLES = 64

    # Each sample seeks to and decodes a single keyframe, so cost doesn't grow with video length.
    # skip=0 because cropdetect ignores the first 2 frames by default.
    # limit is given as a fraction so it scales with bit depth (24/255, ffmpeg's 8-bit default).
    # round=2 keeps the crop aligned to 4:2:0 chroma.
    def sample(t):
        cmd = ['ffmpeg', '-hide_banner', '-ss', str(t), '-skip_frame', 'nokey', '-i', v_path, '-frames:v', '1',
               '-vf', 'cropdetect=limit=0.094:round=2:skip=0', '-an', '-f', 'null', '-']
        stderr = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                text=True, startupinfo=startupinfo, env=env).stderr
        return re.findall(r'crop=(-?\d+):(-?\d+):(-?\d+):(-?\d+)', stderr)

    times = [(i + 0.5) * duration / SAMPLES for i in range(SAMPLES)]
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        boxes = [tuple(map(int, m))
                 for matches in pool.map(sample, times) for m in matches]

    # Union of all boxes, so dark scenes can't over-crop (fully black frames report non-positive sizes)
    boxes = [(w, h, x, y) for w, h, x, y in boxes if w > 0 and h > 0]
    if not boxes:
        return None

    x1 = min(x for _, _, x, _ in boxes)
    y1 = min(y for _, _, _, y in boxes)
    x2 = max(x + w for w, _, x, _ in boxes)
    y2 = max(y + h for _, h, _, y in boxes)
    w, h = x2 - x1, y2 - y1
    if (w, h) == (width, height):
        return None

    return w, h, x1, y1


def find_keyframe(v_path, t, startupinfo, env):
    """Return the timestamp of the first video keyframe at or after t (both absolute, in seconds),
    or None if there is none within the search window"""
    SEARCH_WINDOW = 20
    # Reading seeks by decode timestamp, which precedes a keyframe's presentation timestamp with B-frames
    LOOKBEHIND = 2

    # Only demuxes, so it's cheap. -read_intervals uses absolute timestamps (no start_time offset).
    cmd = ['ffprobe', '-v', '0', '-select_streams', 'v:0', '-read_intervals', f"{t - LOOKBEHIND:.6f}%{t + SEARCH_WINDOW:.6f}",
           '-show_entries', 'packet=pts_time,flags', '-of', 'csv=p=0', v_path]
    output = subprocess.check_output(
        cmd, text=True, startupinfo=startupinfo, env=env)

    for line in output.splitlines():
        pts_time, flags = line.split(',')[:2]
        if 'K' in flags and pts_time != 'N/A' and float(pts_time) >= t:
            return float(pts_time)

    return None


def pad_to_16_9(width, height):
    """Return the centered 16:9 padding (w, h, x, y) for the given size, or None if it already is 16:9"""
    if width * 9 > height * 16:
        w, h = width, -(-width * 9 // 16)
    elif width * 9 < height * 16:
        w, h = -(-height * 16 // 9), height
    else:
        return None

    return w, h, (w - width) // 2, (h - height) // 2


def describe_letterboxes(inner, outer_w, outer_h):
    """Describe the per-side letterbox sizes between an inner (w, h, x, y) box and the outer frame"""
    w, h, x, y = inner
    sides = [(_("top"), y), (_("bottom"), outer_h - h - y),
             (_("left"), x), (_("right"), outer_w - w - x)]
    return " + ".join(f"{name} {size}" for name, size in sides if size)


def describe_mastering_display(side_data_list):
    """Describe the mastering display metadata of a frame's side data, or None if there is none"""
    PRIMARIES_TOLERANCE = 0.005
    NAMED_GAMUTS = {"BT.709": GAMUT_709,
                    "Display P3": GAMUT_P3, "BT.2020": GAMUT_2020}
    UNKNOWN = "Color space unknown"

    mdm = next((d for d in side_data_list if d.get('side_data_type')
               == "Mastering display metadata"), None)
    if mdm is None or 'min_luminance' not in mdm:
        return None

    def value(key):
        return float(Fraction(mdm[key]))

    text = "min: {:.4f} cd/m2, max: {:g} cd/m2".format(
        value('min_luminance'), value('max_luminance'))
    if 'red_x' not in mdm:
        return f"{text} - {UNKNOWN}"

    primaries = np.array([[value(f"{c}_x"), value(f"{c}_y")]
                         for c in ("red", "green", "blue")])
    white = np.array([value('white_point_x'), value('white_point_y')])
    name = next((n for n, gamut in NAMED_GAMUTS.items()
                 if np.allclose(primaries, gamut, atol=PRIMARIES_TOLERANCE)
                 and np.allclose(white, D65, atol=PRIMARIES_TOLERANCE)),
                UNKNOWN)

    return f"{text} - {name}"
