import os
import re
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator, PercentFormatter

from i18n.i18n import _
from analyze.pq import pq_inverse

matplotlib.use("Agg")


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


def wrap_text_to_width(text, max_width, renderer):
    """Greedily wrap text so each line fits max_width pixels, breaking after spaces, dots, dashes or underscores"""
    tokens = re.findall(r"[^ ._-]*[ ._-]?", text.get_text())
    lines, line = [], ""
    for token in filter(None, tokens):
        text.set_text(line + token)
        if line and text.get_window_extent(renderer).width > max_width:
            lines.append(line.rstrip())
            line = token
        else:
            line += token
    text.set_text("\n".join([*lines, line.rstrip()]))


def format_timecode(seconds, pos=None):
    s = round(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02}:{s % 60:02}"


def plot_from_csv(csv_path, width, height, dpi):
    # Layout is tuned for this DPI; the requested DPI is only written as metadata so text and lines keep their pixel size
    RENDER_DPI = 150
    X_TICK_BINS = 18
    TIME_TICK_STEPS = [1, 2, 5, 10, 15, 30, 60, 120,
                       300, 600, 900, 1800, 3600, 7200]
    try:
        with open(csv_path) as f:
            lines = f.read().splitlines()
        # Metadata is stored as leading "# Key: Value" lines
        metadata = dict(line.removeprefix("#").strip().partition(": ")[::2]
                        for line in lines if line.startswith("#"))
        data = np.genfromtxt([line for line in lines if not line.startswith("#")],
                             delimiter=',', skip_header=1)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        t, peak, avg, r709, rp3, r2020, *extra = data.T
        beyond, d65_dist = extra[:1], extra[1:2]

        # No global sharex=True: plots 1 and 2 use time on the X axis, plot 3 uses APL percentage
        fig, (ax1, ax2, ax3) = plt.subplots(
            3, 1, figsize=(width / RENDER_DPI, height / RENDER_DPI), dpi=RENDER_DPI)
        ax2.sharex(ax1)  # Only plot 2 shares plot 1's time axis
        plt.subplots_adjust(hspace=0.2, top=0.92, bottom=0.055)
        input_name = re.sub(r"\.(d_hydra|cm_analyze)\.csv$", "",
                            os.path.basename(csv_path))

        # Per-second sampling uses steps of 1s, so row indices are only frame numbers when every frame was analyzed
        every_frame = len(t) < 2 or t[1] - t[0] < 1.0

        mastering = metadata.pop("Mastering Display", None)
        info = [f"Frames: {len(t)}" if every_frame else f"Samples: {len(t)} (1/s)",
                *(f"{key}: {value}" for key, value in metadata.items())]
        info_text = ", ".join(info)
        if mastering:
            info_text += f"\nMastering Display: {mastering}"
        info_artist = fig.text(0.03, 0.96, info_text,
                               fontsize=9, verticalalignment='center', horizontalalignment='left')

        # Vertically centered in the padding above the top axes, wrapped so it stays clear of the info text
        renderer = fig.canvas.get_renderer()
        title = fig.suptitle(f"HDR Analysis: {input_name}",
                             fontsize=12, y=0.96, verticalalignment='center')
        fig_width, fig_height = fig.bbox.width, fig.bbox.height
        gap = 0.02 * fig_width
        margin = 0.03 * fig_width  # Same as the info text's left margin
        info_right = info_artist.get_window_extent(renderer).x1
        if title.get_window_extent(renderer).x0 < info_right + gap:
            # Center in the space right of the info text instead of the whole figure
            title.set_x(
                (info_right + gap + fig_width - margin) / 2 / fig_width)
            wrap_text_to_width(title, fig_width -
                               info_right - gap - margin, renderer)

        # Push the axes down if the wrapped title doesn't fit in the header with some padding
        header_height = max(title.get_window_extent(renderer).height,
                            info_artist.get_window_extent(renderer).height) + 2 * gap
        if header_height > (1 - fig.subplotpars.top) * fig_height:
            header_center = 1 - header_height / 2 / fig_height
            plt.subplots_adjust(top=1 - header_height / fig_height)
            title.set_y(header_center)
            info_artist.set_y(header_center)

        # One min/max pair per horizontal pixel of the time axes
        n_buckets = max(1, int(ax1.bbox.width))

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
        # Smallest timecode-friendly step that keeps at most X_TICK_BINS intervals; shared with plot 2
        span = t[-1] - t[0]
        time_step = next((s for s in TIME_TICK_STEPS if span / s <= X_TICK_BINS),
                         TIME_TICK_STEPS[-1])
        ax1.xaxis.set_major_locator(MultipleLocator(time_step))
        ax1.xaxis.set_major_formatter(FuncFormatter(format_timecode))
        ax1.set_yticks([pq_inverse(y) for y in y_ticks])
        ax1.set_yticklabels(y_ticks)
        ax1.set_ylim(0, 1)
        ax1.set_ylabel('Brightness (Nits)')
        ax1.set_xlabel('Time (H:MM:SS)')
        ax1.grid(True, alpha=0.2)
        ax1.legend(loc='upper right')

        if every_frame:
            ax1.text(0.01, 0.96, f"MaxCLL Frame: {np.argmax(peak) + 1}\n"
                     f"MaxFALL Frame: {np.argmax(avg) + 1}",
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
        ax2.set_xlabel('Time (H:MM:SS)')
        ax2.grid(True, alpha=0.2)
        ax2.legend(loc='upper right')

        gamut_stats = []
        if beyond:
            # Per-frame means weighted by each frame's share of out-of-Rec.709 pixels give the mean over all such pixels
            out_709 = rp3 + r2020
            avg_beyond = np.average(
                beyond[0], weights=out_709) if out_709.sum() > 0 else 0.0
            gamut_stats.append(
                f"Avg distance beyond Rec.709: {avg_beyond:.2%}")
        if d65_dist:
            # Every frame has the same pixel count, so the mean of frame means is the mean over all pixels
            gamut_stats.append(
                f"Avg distance from D65: {np.mean(d65_dist[0]):.2%}")
        if every_frame:
            gamut_stats += [f"Max P3 Frame: {np.argmax(rp3) + 1}",
                            f"Max Rec.2020 Frame: {np.argmax(r2020) + 1}"]

        if gamut_stats:
            ax2.text(0.01, 0.96, "\n".join(gamut_stats),
                     transform=ax2.transAxes, verticalalignment='top', horizontalalignment='left',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='#CCCCCC'))

        # --- Plot 3: APL percentage histogram (always uses PQ code values, method 2) ---
        apl_data = np.array([pq_inverse(a) for a in avg]) * 100.0
        apl_xlabel = 'APL (%)'

        # Histogram (X axis 0-100%, 100 bins)
        ax3.hist(apl_data, bins=100, range=(0, 100), color='#32CD32',
                 alpha=0.7, edgecolor='white', linewidth=0.5)
        ax3.set_xlim(0, 100)
        ax3.xaxis.set_major_locator(MaxNLocator(
            nbins=X_TICK_BINS, steps=[1, 2, 2.5, 5, 10]))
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
        plt.savefig(save_img, dpi=RENDER_DPI, pil_kwargs={"dpi": (dpi, dpi)})
        plt.close(fig)
        print(_("\n[Done] Chart saved to: {}").format(save_img))
    except Exception as e:
        sys.exit(_("Failed to parse CSV: {}").format(e))
