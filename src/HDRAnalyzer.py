from translations_zh import ZH
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import sys
import os
import csv
import subprocess
import argparse
import json
import locale
import shutil
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import numpy as np
import psutil
from numba import njit
import matplotlib
matplotlib.use("Agg")


# --- i18n ---
def _system_is_chinese():
    # POSIX precedence order first, then the process locale (covers Windows)
    candidates = [os.environ.get(var) for var in (
        "LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG")]
    candidates.append(locale.getlocale()[0])
    lang = next((c for c in candidates if c), "").lower()
    return lang.startswith("zh") or "chinese" in lang


_TRANSLATIONS = ZH if _system_is_chinese() else {}


def _(text):
    return _TRANSLATIONS.get(text, text)


# --- Core color science constants ---
# Rec.2020 to XYZ conversion matrix
M_2020_to_XYZ = np.array([
    [0.636958, 0.144617, 0.168881],
    [0.262700, 0.677998, 0.059302],
    [0.049461, 0.028665, 1.092973]
])
# Rec.2020 luminance coefficients
Y_COEFF = np.array([0.262700, 0.677998, 0.059302])
Y_R, Y_G, Y_B = Y_COEFF.astype(np.float32)

# Gamut primaries (CIE xy)
GAMUT_709 = np.array([[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]])
GAMUT_P3 = np.array([[0.68, 0.32], [0.265, 0.69], [0.15, 0.06]])
D65 = (0.3127, 0.3290)


def rgb_to_xyz_matrix(primaries, white=D65):
    """Build the linear RGB to XYZ matrix from xy primaries and white point"""
    xyz = np.array([[x / y, 1.0, (1 - x - y) / y] for x, y in primaries]).T
    w = np.array([white[0] / white[1], 1.0,
                 (1 - white[0] - white[1]) / white[1]])
    return xyz * np.linalg.solve(xyz, w)


# A color lies inside a gamut's xy triangle iff all its components are >= 0 in that RGB space
M_2020_to_709 = (np.linalg.inv(rgb_to_xyz_matrix(GAMUT_709))
                 @ M_2020_to_XYZ).astype(np.float32)
M_2020_to_P3 = (np.linalg.inv(rgb_to_xyz_matrix(GAMUT_P3))
                @ M_2020_to_XYZ).astype(np.float32)

# PQ EOTF Constants (ST 2084)
m1, m2 = 2610./16384., 2523./4096.*128.
c1, c2, c3 = 3424./4096., 2413./4096.*32., 2392./4096.*32.


def pq_eotf(norm_val):
    """Convert a normalized PQ signal (0-1) to linear light (0-1)"""
    val = np.power(np.maximum(norm_val, 0), 1.0/m2)
    num = np.maximum(val - c1, 0)
    den = c2 - c3 * val
    return np.power(num / den, 1.0/m1)


# Nits for every 10-bit PQ code value
PQ_LUT_NITS = (pq_eotf(np.arange(1024) / 1023.0) * 10000.0).astype(np.float32)


def pq_inverse(nits):
    """Convert nits to a PQ signal value (only used for plot axes)"""
    y = np.clip(nits / 10000.0, 1e-10, 1.0)
    v = np.power(y, m1)
    return np.power((c1 + c2 * v) / (1 + c3 * v), m2)


@njit(nogil=True, cache=True)
def in_gamut(r, g, b, m_from_2020):
    """Check whether a Rec.2020 linear RGB color lies inside the target gamut"""
    for i in range(3):
        if m_from_2020[i, 0] * r + m_from_2020[i, 1] * g + m_from_2020[i, 2] * b < 0:
            return False
    return True


# --- Plotting ---
def minmax_decimate(t, series, n_buckets):
    """Reduce samples to a min/max pair per bucket so narrow peaks and dips survive rasterization"""
    if len(t) <= 2 * n_buckets:
        return t, series

    starts = np.linspace(0, len(t), n_buckets, endpoint=False).astype(int)
    x = np.repeat(t[starts], 2)
    decimated = [np.column_stack((np.minimum.reduceat(y, starts),
                                  np.maximum.reduceat(y, starts))).ravel()
                 for y in series]

    return x, decimated


def max_decimate(t, series, n_buckets):
    """Reduce samples to the max per bucket, for bars drawn up from 0"""
    if len(t) <= n_buckets:
        return t, series

    starts = np.linspace(0, len(t), n_buckets, endpoint=False).astype(int)

    return t[starts], [np.maximum.reduceat(y, starts) for y in series]


def plot_from_csv(csv_path):
    PLOT_DPI = 150
    try:
        data = np.genfromtxt(csv_path, delimiter=',', skip_header=1)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        t, peak, avg, r709, rp3, r2020 = data.T

        # No global sharex=True: plots 1 and 2 use time on the X axis, plot 3 uses APL percentage
        fig, (ax1, ax2, ax3) = plt.subplots(
            3, 1, figsize=(14, 13), dpi=PLOT_DPI)
        ax2.sharex(ax1)  # Only plot 2 shares plot 1's time axis
        # Hide plot 1's tick labels for tidiness
        plt.setp(ax1.get_xticklabels(), visible=False)
        plt.subplots_adjust(hspace=0.2, top=0.92)
        input_name = os.path.basename(csv_path).removesuffix(".analysis.csv")
        fig.suptitle(f"HDR Analysis: {input_name}", fontsize=12)

        # One min/max pair per horizontal pixel of the time axes
        n_buckets = max(1, int(ax1.bbox.width))

        # Per-second sampling uses steps of 1s, so row indices are only frame numbers when every frame was analyzed
        every_frame = len(t) < 2 or t[1] - t[0] < 1.0

        # Plot 1: brightness (PQ axis)
        y_ticks = [0, 0.1, 1, 10, 50, 100, 203, 500, 1000, 4000, 10000]
        x, (peak_pq, avg_pq) = minmax_decimate(
            t, [pq_inverse(peak), pq_inverse(avg)], n_buckets)
        ax1.fill_between(x, peak_pq, color='#D0D8F5', lw=0,
                         label=f"CLL | AvgCLL: {np.mean(peak):.0f} | MaxCLL: {np.max(peak):.0f}")
        ax1.plot(x, peak_pq, color='#4169E1', lw=0.6)
        ax1.fill_between(x, avg_pq, color='#8C6BBF', lw=0,
                         label=f"FALL | AvgFALL: {np.mean(avg):.0f} | MaxFALL: {np.max(avg):.0f}")
        ax1.plot(x, avg_pq, color='#4B0082', lw=0.6)
        ax1.set_xlim(t[0], t[-1])
        ax1.set_yticks([pq_inverse(y) for y in y_ticks])
        ax1.set_yticklabels(y_ticks)
        ax1.set_ylim(0, 1)
        ax1.set_ylabel('Brightness (Nits)')
        ax1.grid(True, alpha=0.2)
        ax1.legend(loc='upper right')

        if every_frame:
            ax1.text(0.01, 0.96, f"MaxCLL Frame: {np.argmax(peak)}\n"
                     f"MaxFALL Frame: {np.argmax(avg)}",
                     transform=ax1.transAxes, verticalalignment='top', horizontalalignment='left',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='#CCCCCC'))

        # Plot 2: gamut ratio
        def gamut_label(name, ratios):
            return f"{name} | Avg: {np.mean(ratios):.2%} | Max: {np.max(ratios):.2%}"

        x, (rp3_dec, r2020_dec) = max_decimate(t, [rp3, r2020], n_buckets)
        ax2.vlines(x, 0, rp3_dec, color='#4CBB5A', lw=0.8,
                   label=gamut_label('P3 (>Rec.709)', rp3))
        ax2.vlines(x, 0, r2020_dec, color='#4169E1', lw=0.8,
                   label=gamut_label('Rec.2020 (>P3)', r2020))
        ax2.set_ylim(0, 1)
        ax2.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax2.set_ylabel('Gamut coverage')
        ax2.set_xlabel('Time (s)')
        ax2.grid(True, alpha=0.2)
        ax2.legend(loc='upper right')

        if every_frame:
            ax2.text(0.01, 0.96, f"Max P3 Frame: {np.argmax(rp3)}\n"
                     f"Max Rec.2020 Frame: {np.argmax(r2020)}",
                     transform=ax2.transAxes, verticalalignment='top', horizontalalignment='left',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='#CCCCCC'))

        # --- Plot 3: APL percentage histogram (always uses PQ code values, method 2) ---
        apl_data = np.array([pq_inverse(a) for a in avg]) * 100.0
        apl_xlabel = 'APL (%)'

        # Histogram (X axis 0-100%, 100 bins)
        ax3.hist(apl_data, bins=100, range=(0, 100), color='#32CD32',
                 alpha=0.7, edgecolor='white', linewidth=0.5)
        ax3.set_xlim(0, 100)
        ax3.set_xlabel(apl_xlabel)
        ax3.set_ylabel('Frame Count')
        ax3.grid(True, alpha=0.2)

        # Mean and median statistics (top left)
        mean_apl = np.mean(apl_data)
        median_apl = np.median(apl_data)

        stats_text_apl = (f"Average APL: {mean_apl:.2f}%\n"
                          f"Median APL: {median_apl:.2f}%")

        ax3.text(0.01, 0.96, stats_text_apl, transform=ax3.transAxes,
                 fontsize=10, verticalalignment='top', horizontalalignment='left',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='#CCCCCC'))

        save_img = csv_path.replace('.csv', '.png')
        plt.savefig(save_img, dpi=PLOT_DPI)
        plt.close(fig)
        print(_("\n[Done] Chart saved to: {}").format(save_img))
    except Exception as e:
        sys.exit(_("Failed to parse CSV: {}").format(e))


# --- CLI ---
def parse_args():
    parser = argparse.ArgumentParser(description=_(
        "Analyze brightness, gamut and APL of HDR (PQ) videos."))
    parser.add_argument("--plot-only", action="store_true",
                        help=_("Treat input as an existing analysis CSV and only generate the chart"))
    parser.add_argument("--per-second", action="store_true",
                        help=_("Sample once per second instead of every frame (faster)"))
    parser.add_argument("input", help=_(
        "HDR video file, or CSV file with --plot-only"))

    args = parser.parse_args()
    if not os.path.isfile(args.input):
        parser.error(_("File not found: {}").format(args.input))
    if not args.plot_only and args.input.lower().endswith('.csv'):
        parser.error(
            _("A CSV file can only be used with --plot-only. Please provide a video file."))
    return args


# --- Core analysis logic ---
@njit(nogil=True, cache=True)
def analyze_frame(planes):
    """Return (peak, avg, r709, rp3, r2020) for 10-bit gbrp planes of shape (3, H, W)"""
    _, height, width = planes.shape
    total_px = height * width

    peak = np.float32(0.0)
    nits_sum = 0.0
    c709 = cp3 = c2020 = 0

    for y in range(height):
        for x in range(width):
            # PQ conversion via lookup table (gbrp plane order: G, B, R)
            g = PQ_LUT_NITS[planes[0, y, x]]
            b = PQ_LUT_NITS[planes[1, y, x]]
            r = PQ_LUT_NITS[planes[2, y, x]]

            # Brightness (full frame, denominator includes black bars)
            nits = Y_R * r + Y_G * g + Y_B * b
            peak = max(peak, nits)
            nits_sum += nits

            # Gamut (pixels below 1 nit count as Rec.709)
            if nits < 1.0 or in_gamut(r, g, b, M_2020_to_709):
                c709 += 1
            elif in_gamut(r, g, b, M_2020_to_P3):
                cp3 += 1
            else:
                c2020 += 1

    return float(peak), nits_sum / total_px, c709 / total_px, cp3 / total_px, c2020 / total_px


def pick_worker_count(width, height):
    """Number of frames to analyze concurrently, bounded by available RAM and CPU count"""
    RAM_BUDGET_FRACTION = 0.75

    # analyze_frame allocates no intermediates, so each in-flight frame only holds its raw buffer
    frame_cost = width * height * 3 * 2
    budget = psutil.virtual_memory().available * RAM_BUDGET_FRACTION

    return max(1, min(os.cpu_count() or 1, int(budget // frame_cost)))


def analyze_video(v_path, per_second=False):
    """Return rows of [time, peak, avg, r709, rp3, r2020] per sampled frame"""
    # Hide console window on Windows (STARTUPINFO only exists there)
    startupinfo = None
    if sys.platform == "win32":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

    # Get duration, resolution and frame rate
    probe_cmd = ['ffprobe', '-v', '0', '-select_streams', 'v:0',
                 '-show_entries', 'stream=width,height,avg_frame_rate:format=duration', '-of', 'json', v_path]
    probe = json.loads(subprocess.check_output(
        probe_cmd, startupinfo=startupinfo))
    total_duration = float(probe['format']['duration'])
    stream = probe['streams'][0]
    width, height = stream['width'], stream['height']
    frame_rate = Fraction(stream['avg_frame_rate'])

    # Build FFmpeg command
    # Force HDR10 YUV->RGB conversion in case of missing/incorrect stream tags
    filters = ['scale=in_color_matrix=bt2020:in_range=limited']
    if per_second:
        filters.insert(0, "fps=1")

    cmd = ['ffmpeg', '-hwaccel', 'auto', '-i', v_path, '-vf', ','.join(filters),
           '-pix_fmt', 'gbrp10le', '-f', 'rawvideo', 'pipe:1']

    # 10bit buffer size
    frame_bytes = width * height * 3 * 2

    results = []
    t_step = 1.0 if per_second else float(1 / frame_rate)

    max_in_flight = pick_worker_count(width, height)
    print("Threads: " + str(max_in_flight))

    print(_("\n>>> Starting analysis: {}").format(os.path.basename(v_path)))
    print(_("    Mode: native {}x{}").format(width, height))
    print("-" * 60)

    def collect(future):
        peak, *rest = future.result()
        time = len(results) * t_step
        results.append([time, peak, *rest])

        # Progress bar
        progress = time / total_duration * 100
        sys.stdout.write(_("\rProgress: [{progress:>5.1f}%] | Time: {time:>6.1f}s | Peak: {peak:>5.0f} nits")
                         .format(progress=progress, time=time, peak=peak))
        sys.stdout.flush()

    # Frames are analyzed in worker threads (the numba kernel releases the GIL) while the next ones are read.
    # In-flight frames are bounded by available RAM because each one holds its raw buffer.
    pending = deque()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, startupinfo=startupinfo) as proc, \
            ThreadPoolExecutor(max_workers=max_in_flight) as pool:
        while True:
            data = proc.stdout.read(frame_bytes)
            if not data:
                break

            raw = np.frombuffer(data, dtype=np.uint16).reshape(
                (3, height, width))
            pending.append(pool.submit(analyze_frame, raw))

            if len(pending) >= max_in_flight:
                collect(pending.popleft())

        while pending:
            collect(pending.popleft())

    return results


def run_main():
    args = parse_args()

    if args.plot_only:
        plot_from_csv(args.input)
        return

    v_path = args.input

    # --- FFmpeg dependency check ---
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        sys.exit(_("FFmpeg was not found!\n\n"
                   "This software relies on FFmpeg for video decoding.\n"
                   "Please make sure FFmpeg is installed and its bin directory is added to the PATH environment variable."))

    results = analyze_video(v_path, args.per_second)

    csv_fn = v_path + ".analysis.csv"
    with open(csv_fn, 'w', newline='') as f:
        csv.writer(f).writerows(
            [['Time', 'Peak', 'Avg', 'R709', 'RP3', 'R2020']] + results)

    print(_("\n\nAnalysis complete! CSV saved.\nGenerating chart..."))
    plot_from_csv(csv_fn)


if __name__ == "__main__":
    run_main()
