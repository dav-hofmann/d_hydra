# d_hydra 📊

Based on [HDR Video Analyzer](https://github.com/HiBluey/HDR_Video_Analyzer)

**d_hydra** is a high-performance Python tool designed to analyze brightness (nits), color gamut coverage (Rec.709 / P3 / Rec.2020) and APL% of HDR video files.

## Differences to HDR Video Analyzer 📊

- **35x** faster for full analysis! (255s vs 7.2s for [this Jolt clip, provided by the Kodi team](https://mega.nz/file/GShnVJxS#PQWSfOsd5L3nMq1WBIRkvnKDW8uYRGibDjK9UFzwNrI))
- New metrics for a better assessment of overall vibrancy: "Average distance beyond Rec. 709", "Average distance from D65"
- Time-wise stepping is now only "per frame" (default) or "per second", since analyzing only every two seconds no longer changes the overall runtime.
- English texts! (I kept Chinese though. It was updated by AI where I made changes in English.)
- Added option `--autocrop`, which isn't standards conform but reflects the actual image content.
- Subsampling is no longer offered as an option. Analysis is now so fast that it adds no benefit.
- Configurable chart size/DPI.

### Bug fixes

- MaxCLL/MaxFALL was calculated based on luminance, not max RGB value.
- Time-wise sampling bug - fixed 0.0416s was used, which is about 0.16% shorter than 1/24, so a 2-hour 24 fps video ends up about 11.5s short. (We now based things on `avg_frame_rate` with `ffprobe`.)
- ffmpeg's YUV->RGB conversion (swscale) read ~2% low in nits for limited-range input, regardless of output bit depth and accuracy flags. So we convert ourselves (honoring the stream's chroma siting), which is also faster.
- A BT.2020 matrix error led to slightly distorted results for gamut coverage figures.

## 📖 Usage

### 🛠️ Requirements

* **ffmpeg/ffprobe** (Must be installed and added to your system `PATH`).

Download [latest release](https://github.com/dav-hofmann/d_hydra/releases).

* `--per-second`: Sample only once per second. By default, every frame is analyzed.
* `--autocrop`: Crop letterboxes (if they exist) instead of padding to 16:9. Not standards-conform but gives a better sense of the actual image content.
* `--plot-only`: Re-draw the chart from a previously generated `.csv`.

**Result**:
* A `.csv` file containing various data per frame.
* A `.png` chart visualizing the analysis.

## Notes about results

Most things can be interpreted with knowledge of industry terminology. But the following metrics are maybe not as easily understood:

### Average distance beyond Rec. 709

All pixels of a video could lie outside of Rec.709 but still only barely. So this is an average of how far outside the gamut the pixels that are outside are. 0% = At edge of Rec.709, 100% = At edge of Rec.2020.

### Why is MaxCLL much higher than in the video metadata?

Chroma sub-sampling (i.e. going from 4:4:4 to 4:2:0) and compression can increase the brightness of highly saturated pixels pretty drastically.

## Running from source

### 🛠️ Further requirements

* **[uv](https://docs.astral.sh/uv/)** (installs Python and dependencies automatically)

```bash
uv run src/d_hydra.py [--per-second] [--autocrop] VIDEO
uv run src/d_hydra.py --plot-only CSV

# OR - if you're on Linux
./run.sh [--per-second] [--autocrop] VIDEO
./run.sh --plot-only CSV
```

## Development

- Download [Jolt.mkv](https://mega.nz/file/GShnVJxS#PQWSfOsd5L3nMq1WBIRkvnKDW8uYRGibDjK9UFzwNrI) (Try https://kodi.wiki/view/Samples if the link is broken) into the root directory for running tests or working with the committed reference analysis (which is based on `--autocrop`).

## ⚙️ Technical Details

### The "Confidence Filter"

Dark scenes in HDR often contain sensor noise. A simple brightness threshold isn't enough. This tool applies a secondary check on the total XYZ energy. If a pixel is "bright" but has extremely low chromatic energy, it is treated as noise (Rec.709) rather than possibly false high-saturation color.

### Chroma siting and how it affects MaxCLL

Noticing some discrepancies, to validate CLL values, I evaluated a few bright frames with other tools (interpolation is related to Chroma). Frames evaluated are 133, 156, 174 and 180. For Natron, I piped raw input (with YCbCr settings `Rec.2020` and `Video`) through expressions `m1=0.1593017578125; m2=78.84375; c1=0.8359375; c2=18.8515625; c3=18.6875; e=pow(r,1/m2); 10000*pow(max(e-c1,0)/(c2-c3*e),1/m1)` and `max(r, max(g, b))`.

| Method | 133 | 156 | 174 | 180 | Order (brightest first) |
|---|---|---|---|---|---|
| Natron | 744 | 763 | 715 | **823** | 180 > 156 > 133 > 174 |
| d_hydra | 709 | **804** | 701 | 773 | 156 > 180 > 133 > 174 |
| FFmpeg bilinear | 692 | **784** | 684 | 754 | same as d_hydra |
| FFmpeg lanczos | 712 | **784** | 690 | 783 | same as d_hydra |
| FFmpeg lanczos, default siting | 730 | 737 | 699 | **809** | same as Natron |

Like FFmpeg's defaults, Natron seems to ignore the Chroma siting declared in the file.

Unlike FFmpeg and Natron, which seem to use `center` siting as the fallback when none is declared, we use `left`, as that's [the most common across standards](https://academysoftwarefoundation.github.io/EncodingGuidelines/ChromaSiting.html#what-specifications-ask-for). This can cause differences as shown above.

## Dev notes

- Things don't really scale after 16 threads but there's also no punishment, so we just use what's available.

```
1 thread
89.79s user 6.76s system 252% cpu 38.283 total

4 threads
99.11s user 8.62s system 932% cpu 11.557 total

8 threads
115.87s user 9.98s system 1640% cpu 7.672 total

16 threads
133.74s user 12.03s system 2138% cpu 6.815 total

32 threads
80.14s user 14.62s system 1417% cpu 6.687 total
```

- Hardware acceleration is `auto` but performance benefit is minimal at least on my machine:

```
# SW
135.30s user 12.53s system 2170% cpu 6.811 total
# HW
80.24s user 14.55s system 1407% cpu 6.733 total
```