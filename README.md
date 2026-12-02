# David's HDR Video Analyzer 📊

Based on [HDR Video Analyzer](https://github.com/HiBluey/HDR_Video_Analyzer)

**HDR Video Analyzer** is a high-performance Python tool designed to analyze brightness (Nits) and color gamut coverage (Rec.709 / P3 / Rec.2020) and APL% of HDR video files.

## Differences to HDR Video Analyzer 📊

- **17x** faster for full analysis! (255s vs 15s for `Jolt.mkv`)
- Subsampling is no longer offered because our analysis is now so fast that it has become irrelevant.

## 🛠️ Requirements

* **Python 3.x**
* **FFmpeg** (Must be installed and added to your system `PATH`).

## 📖 Usage

```bash
# In a devcontainer or venv that you've activated:
./install_deps.sh
# OR install dependencies as listed in requirements.txt manually

# then ...
python src/HDRAnalyzer.py [--interval {1,2}] VIDEO
python src/HDRAnalyzer.py --plot-only CSV
```

* `--interval`: Sample only once every 1 or 2 seconds. By default, every frame is analyzed.
* `--plot-only`: Re-draw the chart from a previously generated `.csv`.

**Result**:
* A `.csv` file containing timestamped Nits and Gamut data.
* A `.png` chart visualizing the analysis.

## 📊 Output Explanation

The tool generates a CSV and a Chart with two sections:

1.  **Brightness (Top Chart)**:
    * **Peak Nits**: The maximum brightness of the brightest pixel in the frame (or sampled area).
    * **Avg Nits**: The average brightness of the frame.
    * *Axis is plotted in PQ space but labeled in Nits.*

2.  **Gamut Ratio (Bottom Chart)**:
    * **Rec.709 / Dark**: Pixels that are either dark (< 1.0 nits), low confidence, or within the standard Rec.709 triangle.
    * **P3**: Pixels that exceed Rec.709 but fall within DCI-P3.
    * **Rec.2020**: Pixels that exceed DCI-P3 boundaries.

## ⚙️ Technical Details

### Why NOT "Pad to 16:9"?
Cropping is irrelevant. Content should only be analyzed in its native aspect ratio.

### The "Confidence Filter"
Dark scenes in HDR often contain sensor noise. A simple brightness threshold isn't enough. This tool applies a secondary check on the total XYZ energy. If a pixel is "bright" but has extremely low chromatic energy, it is treated as noise (Rec.709) rather than false high-saturation color.

## Dev notes

- After our optimizations, limiting factors are now ffmpeg decoding and piping data into Python. (ffmpeg decode and RGB conversion: ~9s, piping without analysis: ~14s, full analysis for each frame: ~15s)
- I attempted to do RGB conversion on our side which was faster but the results were slightly different from ffmpeg. So we leave YUV -> RGB conversion to FFmpeg, assuming that it's done correctly.
- Things don't scale after 2 threads but there's also no punishment, so we just use what's available.

```
1 thread
78.94s user 17.63s system 502% cpu 19.219 total

2 threads
82.23s user 18.97s system 653% cpu 15.478 total

4 threads
82.00s user 18.68s system 660% cpu 15.235 total

32 threads
82.08s user 18.89s system 673% cpu 14.996 total
```

## Copyright notes

Demo material analyzed from: https://kodi.wiki/view/Samples
