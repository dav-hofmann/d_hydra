import sys
import os
import csv
import argparse
import shutil

from i18n.i18n import _


# --- CLI ---
def parse_args():
    parser = argparse.ArgumentParser(description=_(
        "Analyze brightness, gamut and APL of HDR (PQ) videos."))
    parser.add_argument("--autocrop", action="store_true",
                        help=_("Crop possible letterboxes (unless they are variable, Nolan-style - in which case the smallest out of 64 analyzed frames is used) instead of padding to 16:9"))
    parser.add_argument("--per-second", action="store_true",
                        help=_("Sample once per second instead of every frame"))
    parser.add_argument("--plot-only", action="store_true",
                        help=_("Treat input as an existing analysis CSV and only generate the chart"))
    parser.add_argument("--plot-size", type=int, nargs=3, metavar=("WIDTH", "HEIGHT", "DPI"),
                        default=(2100, 1950, 72),
                        help=_("Chart width and height in pixels, and DPI (default: %(default)s)"))
    parser.add_argument("input", help=_(
        "HDR video file, or CSV file with --plot-only"))

    args = parser.parse_args()
    if not os.path.isfile(args.input):
        parser.error(_("File not found: {}").format(args.input))
    if any(v <= 0 for v in args.plot_size):
        parser.error(_("--plot-size values must be positive"))
    if not args.plot_only and args.input.lower().endswith('.csv'):
        parser.error(
            _("A CSV file can only be used with --plot-only. Please provide a video file."))
    return args


def run_main():
    args = parse_args()

    # Heavy imports (matplotlib, numba) are deferred so --help and argument errors return quickly
    from plot import plot_from_csv

    if args.plot_only:
        plot_from_csv(args.input, *args.plot_size)
        return

    v_path = args.input

    # --- FFmpeg dependency check ---
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        sys.exit(_("FFmpeg was not found!\n\n"
                   "This software relies on FFmpeg for video decoding.\n"
                   "Please make sure FFmpeg is installed and its bin directory is added to the PATH environment variable."))

    # No import at the top to keep CLI without analysis snappy
    from analyze.analyze import analyze_video

    results, metadata = analyze_video(v_path, args.per_second, args.autocrop)

    csv_fn = v_path + ".analysis.csv"
    with open(csv_fn, 'w', newline='') as f:
        f.writelines(f"# {key}: {value}\n" for key, value in metadata.items())
        csv.writer(f).writerows(
            [['Time', 'Peak', 'Avg', 'R709', 'RP3', 'R2020', 'Beyond709', 'D65Dist']] + results)

    print(_("\n\nAnalysis complete! CSV saved.\nGenerating chart..."))
    plot_from_csv(csv_fn, *args.plot_size)


if __name__ == "__main__":
    run_main()
