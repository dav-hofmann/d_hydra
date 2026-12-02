# d_hydra 📊

Based on [HDR Video Analyzer](https://github.com/HiBluey/HDR_Video_Analyzer)

**d_hydra** is a high-performance Python tool designed to analyze brightness (nits), color gamut coverage (Rec.709 / P3 / Rec.2020) and APL% of HDR video files.

## Differences to HDR Video Analyzer 📊

- **17x** faster for full analysis! (255s vs 15s for `Jolt.mkv`)
- English texts! (I kept Chinese though. But it was updated by AI where I made...)
- No padding to 16:9, as that would distort results.
- Subsampling is no longer offered because our analysis is now so fast that it has become irrelevant.
- Time-wise stepping is now only "by frame" (default) or "by second", since analyzing only every two seconds took just as long. (For a 90 min. video, I saw ~41 min. for analysis per frame and ~6 min. with only one frame per second.)

### Bug fixes

- Time-wise sampling bug - fixed 0.0416s was used, which is about 0.16% shorter than 1/24, so a 2-hour 24 fps video ends up about 11.5s short. (We now based things on `avg_frame_rate` with `ffprobe`.)

## 📖 Usage

### 🛠️ Requirements

* **ffmpeg/ffprobe** (Must be installed and added to your system `PATH`).

Download release builds or... run from source:

### Running from source

#### 🛠️ Further requirements

* **[uv](https://docs.astral.sh/uv/)** (installs Python and dependencies automatically)

```bash
uv run src/d_hydra.py [--per-second] VIDEO
uv run src/d_hydra.py --plot-only CSV

# OR - if you're on Linux
./run.sh [--per-second] VIDEO
./run.sh --plot-only CSV
```

* `--per-second`: Sample only once per second. By default, every frame is analyzed.
* `--plot-only`: Re-draw the chart from a previously generated `.csv`.

**Result**:
* A `.csv` file containing timestamped Nits and Gamut data.
* A `.png` chart visualizing the analysis.

## Development

- Download [Jolt.mkv](https://mega.nz/file/GShnVJxS#PQWSfOsd5L3nMq1WBIRkvnKDW8uYRGibDjK9UFzwNrI) (Try https://kodi.wiki/view/Samples if the link is broken) into the root directory for running tests or working with the committed reference analysis.

## ⚙️ Technical Details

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
