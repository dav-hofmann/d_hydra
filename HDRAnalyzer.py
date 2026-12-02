from translations_zh import ZH
import matplotlib.pyplot as plt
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
import numpy as np
import psutil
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


def in_gamut(rgb, m_from_2020):
    """Check whether Rec.2020 linear RGB rows lie inside the target gamut"""
    return np.all(rgb @ m_from_2020.T >= 0, axis=1)


# --- Plotting ---
def plot_from_csv(csv_path):
    try:
        data = np.genfromtxt(csv_path, delimiter=',', skip_header=1)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        t, peak, avg, r709, rp3, r2020 = data.T

        # No global sharex=True: plots 1 and 2 use time on the X axis, plot 3 uses APL percentage
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 13))
        ax2.sharex(ax1)  # Only plot 2 shares plot 1's time axis
        # Hide plot 1's tick labels for tidiness
        plt.setp(ax1.get_xticklabels(), visible=False)
        plt.subplots_adjust(hspace=0.2)
        fig.suptitle(
            f"HDR Analysis: {os.path.basename(csv_path)}", fontsize=12)

        # Plot 1: brightness (PQ axis)
        y_ticks = [0, 0.1, 1, 10, 50, 100, 203, 500, 1000, 4000, 10000]
        ax1.plot(t, [pq_inverse(p) for p in peak],
                 color='#FF8C00', lw=0.8, label='Peak (Nits)')
        ax1.plot(t, [pq_inverse(a) for a in avg],
                 color='#1E90FF', lw=0.8, label='Avg (Nits)')
        ax1.set_yticks([pq_inverse(y) for y in y_ticks])
        ax1.set_yticklabels(y_ticks)
        ax1.set_ylim(0, 1)
        ax1.set_ylabel('Brightness (Nits)')
        ax1.grid(True, alpha=0.2)
        ax1.legend(loc='upper right')

        # Four brightness statistics (bottom right)
        max_cll = np.max(peak)
        ave_cll = np.mean(peak)
        max_fall = np.max(avg)
        ave_fall = np.mean(avg)

        stats_text = (f"MaxCLL: {max_cll:.0f} nits\n"
                      f"AveCLL: {ave_cll:.0f} nits\n"
                      f"MaxFALL: {max_fall:.0f} nits\n"
                      f"AveFALL: {ave_fall:.0f} nits")

        ax1.text(0.99, 0.04, stats_text, transform=ax1.transAxes,
                 fontsize=10, verticalalignment='bottom', horizontalalignment='right',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='#CCCCCC'))

        # Plot 2: gamut ratio
        ax2.stackplot(t, r709, rp3, r2020, colors=['#BBBBBB', '#F4D03F', '#E74C3C'],
                      labels=['Rec.709', 'P3 (outside 709)', 'Rec.2020 (outside P3)'])
        ax2.set_ylim(0, 1)
        ax2.set_ylabel('Gamut Ratio')
        ax2.set_xlabel('Time (s)')
        ax2.legend(loc='lower left')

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

        # Mean and median statistics (bottom right)
        mean_apl = np.mean(apl_data)
        median_apl = np.median(apl_data)

        stats_text_apl = (f"Average APL: {mean_apl:.2f}%\n"
                          f"Median APL: {median_apl:.2f}%")

        ax3.text(0.99, 0.04, stats_text_apl, transform=ax3.transAxes,
                 fontsize=10, verticalalignment='bottom', horizontalalignment='right',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='#CCCCCC'))

        save_img = csv_path.replace('.csv', '.png')
        plt.savefig(save_img, dpi=150)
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
    parser.add_argument("--interval", choices=["frame", "1", "2"], default="1",
                        help=_("Sampling interval: every frame (very slow), once per second, or once every 2 seconds (default: %(default)s)"))
    parser.add_argument("--full-pixel", action="store_true",
                        help=_("Analyze all 8.3 million pixels per frame instead of every other pixel (slower)"))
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
def analyze_frame(planes):
    """Return (peak, avg, r709, rp3, r2020) for 10-bit gbrp planes of shape (3, H, W)"""
    # 1. PQ conversion via lookup table (gbrp plane order: G, B, R)
    g, b, r = (PQ_LUT_NITS[plane] for plane in planes)

    # 2. Brightness calculation (full frame, denominator includes black bars)
    nits_map = Y_R * r + Y_G * g + Y_B * b
    peak = float(np.max(nits_map))
    avg = float(np.mean(nits_map, dtype=np.float64))

    # 3. Gamut calculation (pixels below 1 nit count as Rec.709)
    total_px = nits_map.size

    mask_bright = nits_map >= 1.0
    bright_rgb = np.stack(
        [r[mask_bright], g[mask_bright], b[mask_bright]], axis=-1)
    n_bright = len(bright_rgb)

    in_709 = in_gamut(bright_rgb, M_2020_to_709)
    in_p3 = in_gamut(bright_rgb, M_2020_to_P3)

    c709 = np.count_nonzero(in_709) + (total_px - n_bright)
    cp3 = np.count_nonzero(in_p3 & ~in_709)
    c2020 = n_bright - np.count_nonzero(in_p3)

    return peak, avg, c709/total_px, cp3/total_px, c2020/total_px


def pick_worker_count(width, height, use_subsample):
    """Number of frames to analyze concurrently, bounded by available RAM and CPU count"""
    # Measured peak of analyze_frame is ~45 bytes per analyzed pixel; rounded up for headroom
    BYTES_PER_ANALYZED_PX = 48
    RAM_BUDGET_FRACTION = 0.75
    MAX_WORKERS = 4

    raw_bytes = width * height * 3 * 2
    analyzed_px = ((height + 1) // 2) * ((width + 1) //
                                         2) if use_subsample else width * height
    frame_cost = raw_bytes + analyzed_px * BYTES_PER_ANALYZED_PX

    budget = psutil.virtual_memory().available * RAM_BUDGET_FRACTION

    # Scale between 1 and MAX_WORKERS
    return max(1, min(MAX_WORKERS, int(budget // frame_cost)))


def analyze_video(v_path, fps_val, use_subsample):
    """Return rows of [time, peak, avg, r709, rp3, r2020] per sampled frame"""
    # Hide console window on Windows (STARTUPINFO only exists there)
    startupinfo = None
    if sys.platform == "win32":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

    # Get duration and resolution
    probe_cmd = ['ffprobe', '-v', '0', '-select_streams', 'v:0',
                 '-show_entries', 'stream=width,height:format=duration', '-of', 'json', v_path]
    probe = json.loads(subprocess.check_output(
        probe_cmd, startupinfo=startupinfo))
    total_duration = float(probe['format']['duration'])
    width, height = probe['streams'][0]['width'], probe['streams'][0]['height']

    # Build FFmpeg command
    # Force HDR10 YUV->RGB conversion in case of missing/incorrect stream tags
    filters = ['scale=in_color_matrix=bt2020:in_range=limited']
    if fps_val != "0":
        filters.insert(0, f"fps={fps_val}")

    cmd = ['ffmpeg', '-hwaccel', 'auto', '-i', v_path, '-vf', ','.join(filters),
           '-pix_fmt', 'gbrp10le', '-f', 'rawvideo', 'pipe:1']

    # 10bit buffer size
    frame_bytes = width * height * 3 * 2

    results = []
    t_step = 1.0 if fps_val == "1" else (2.0 if fps_val == "0.5" else 0.0416)

    max_in_flight = pick_worker_count(width, height, use_subsample)
    print("Threads: " + str(max_in_flight))

    print(_("\n>>> Starting analysis: {}").format(os.path.basename(v_path)))
    print(_("    Mode: native {}x{} {}").format(width, height, _(
        "(subsampled)") if use_subsample else _("(full pixel)")))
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

    # Frames are analyzed in worker threads (NumPy releases the GIL) while the next ones are read.
    # In-flight frames are bounded by available RAM because each one holds sizable intermediates.
    pending = deque()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, startupinfo=startupinfo) as proc, \
            ThreadPoolExecutor(max_workers=max_in_flight) as pool:
        while True:
            data = proc.stdout.read(frame_bytes)
            if not data:
                break

            raw = np.frombuffer(data, dtype=np.uint16).reshape(
                (3, height, width))
            process_data = raw[:, ::2, ::2] if use_subsample else raw
            pending.append(pool.submit(analyze_frame, process_data))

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
    fps_val = {"frame": "0", "1": "1", "2": "0.5"}[args.interval]
    use_subsample = not args.full_pixel

    # --- FFmpeg dependency check ---
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        sys.exit(_("FFmpeg was not found!\n\n"
                   "This software relies on FFmpeg for video decoding.\n"
                   "Please make sure FFmpeg is installed and its bin directory is added to the PATH environment variable."))

    results = analyze_video(v_path, fps_val, use_subsample)

    csv_fn = v_path + ".analysis.csv"
    with open(csv_fn, 'w', newline='') as f:
        csv.writer(f).writerows(
            [['Time', 'Peak', 'Avg', 'R709', 'RP3', 'R2020']] + results)

    print(_("\n\nAnalysis complete! CSV saved.\nGenerating chart..."))
    plot_from_csv(csv_fn)


if __name__ == "__main__":
    run_main()
