# d_hydra 📊

Based on [HDR Video Analyzer](https://github.com/HiBluey/HDR_Video_Analyzer)

**d_hydra** is a high-performance Python tool designed to analyze brightness (nits), color gamut coverage (Rec.709 / P3 / Rec.2020) and APL% of HDR video files.

## Differences to HDR Video Analyzer 📊

- **25x** faster for full analysis! (255s vs 10s for `Jolt.mkv`)
- New metrics for a better assessment of overall vibrancy: "Average distance beyond Rec. 709", "Average distance from D65"
- Time-wise stepping is now only "per frame" (default) or "per second", since analyzing only every two seconds no longer changes the runtime. (For a 90 min. 4K video, I saw ~21 min. for analysis per frame and ~7 min. with only one frame per second.)
- English texts! (I kept Chinese though. It was updated by AI where I made changes in English.)
- Added option `--autocrop`, which isn't standards conform but reflects the actual image content.
- Subsampling is no longer offered as an option. Processing is now so fast that it is only limited by ffmpeg decoding and data transfer into Python, not our analysis.
- Configurable chart size/DPI.

### Bug fixes

- MaxCLL/MaxFALL was calculated based on luminance, not max RGB value.
- Time-wise sampling bug - fixed 0.0416s was used, which is about 0.16% shorter than 1/24, so a 2-hour 24 fps video ends up about 11.5s short. (We now based things on `avg_frame_rate` with `ffprobe`.)
- ffmpeg's YUV->RGB conversion (swscale) read ~2% low in nits for limited-range input, regardless of output bit depth and accuracy flags. So we convert ourselves (honoring the stream's chroma siting), which is also faster.
- A BT.2020 matrix error led to slightly distorted results for gamut coverage figures.

## 📖 Usage

### 🛠️ Requirements

* **ffmpeg/ffprobe** (Must be installed and added to your system `PATH`).

Download [latest release](https://github.com/dav-hofmann/d_hydra/releases) or... run from source:

### Running from source

#### 🛠️ Further requirements

* **[uv](https://docs.astral.sh/uv/)** (installs Python and dependencies automatically)

```bash
uv run src/d_hydra.py [--per-second] [--autocrop] VIDEO
uv run src/d_hydra.py --plot-only CSV

# OR - if you're on Linux
./run.sh [--per-second] [--autocrop] VIDEO
./run.sh --plot-only CSV
```

* `--per-second`: Sample only once per second. By default, every frame is analyzed.
* `--autocrop`: Crop letterboxes (if they exist) instead of padding to 16:9. Not standards conform.
* `--plot-only`: Re-draw the chart from a previously generated `.csv`.

**Result**:
* A `.csv` file containing timestamped Nits and Gamut data.
* A `.png` chart visualizing the analysis.

## Notes about results

Most things can be interpreted with knowledge of industry terminology. But the following metrics are maybe not as easily understood:

### Average distance beyond Rec. 709

All pixels of a video could lie outside of Rec.709 but still only barely. So this is an average of how far outside the gamut the pixels that are outside are. 0% = At edge of Rec.709, 100% = At edge of Rec.2020.

### Why is MaxCLL much higher than in the video metadata?

Chroma sub-sampling (i.e. going from 4:4:4 to 4:2:0) and compression can increase the brightness of highly saturated pixels pretty drastically.

## Development

- Download [Jolt.mkv](https://mega.nz/file/GShnVJxS#PQWSfOsd5L3nMq1WBIRkvnKDW8uYRGibDjK9UFzwNrI) (Try https://kodi.wiki/view/Samples if the link is broken) into the root directory for running tests or working with the committed reference analysis (which is based on `--autocrop`).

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
