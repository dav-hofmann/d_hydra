# d_hydra 📊

Based on [HDR Video Analyzer](https://github.com/HiBluey/HDR_Video_Analyzer)

**d_hydra** is a high-performance Python tool designed to analyze brightness (nits), color gamut coverage (Rec.709 / P3 / Rec.2020) and APL% of HDR video files.

## Differences to HDR Video Analyzer 📊

- **34x** faster for full analysis! (255s vs 7.6s for [this Jolt clip, provided by the Kodi team](https://mega.nz/file/GShnVJxS#PQWSfOsd5L3nMq1WBIRkvnKDW8uYRGibDjK9UFzwNrI))
- Uses a strategy similar to Dolby and supports using Dolby's `cm_analyze` for gathering the data.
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
* OPTIONAL: **[Dolby's cm_analyze](https://customer.dolby.com/content-creation-and-delivery/dolby-vision-professional-tools)** (See more about this below)

Download [latest release](https://github.com/dav-hofmann/d_hydra/releases).

* `--per-second`: Sample only once per second. By default, every frame is analyzed.
* `--autocrop`: Crop letterboxes (if they exist) instead of padding to 16:9. Not standards-conform but gives a better sense of the actual image content.
* `--plot-only`: Re-draw the chart from a previously generated `.csv`.
* `--use-cm-analyzer`: Measure CLL/FALL/APL with Dolby's `cm_analyze`. ~5x slower.

**Result**:
* A `.csv` file containing various data per frame.
* A `.png` chart visualizing the analysis.

## Notes about results

### Frame numbering starts with video stream

... not container start. E.g. `Jolt.mkv`, used as an example here, actually starts at 1s.

### "Average distance beyond Rec. 709"

All pixels of a video could lie outside of Rec.709 but still only barely. So this metric is an average of how far outside the gamut the pixels that are outside are. 0% = At edge of Rec.709, 100% = At edge of Rec.2020.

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

### MaxCLL/MaxFALL calculation

Designed to be as close as possible to [Dolby's cm_analyze](https://customer.dolby.com/content-creation-and-delivery/dolby-vision-professional-tools/), using max RGB, 8x8 block averages and Spline36 upsampling:

| | MaxCLL (ours / Dolby) | MaxFALL (ours / Dolby) |
|---|---|---|
| Jolt.mkv | 616.3 / 616.3 | 8.030 / 8.006 |
| [2021 LG OLED l Ink Art](https://www.youtube.com/watch?v=WO2b03Zdu4Q) | 4661.6 / 4785.4 (−2.6%) | 192.28 / 192.26 |

I chose "2021 LG OLED l Ink Art" as a second examples because it contains a few frames where max RGB for individual pixels exceeds 10,000 nits. This made it clear that Dolby can't be using individual pixels. There are still small differences that I haven't been able to track down but given that even in such an extreme scenario, the difference is only 2.6%, I think we're close enough.

The remaining difference comes from Dolby's handling of values above the normal signal range ("super-whites"), which AI couldn't fully work out. We clip RGB to [0,1] (where 1 is 10,000 nits) because it matches Dolby more closely than not clipping.

Why this decision? It's less accurate (a bright pixel is a bright pixel) but it's what Dolby does, it's closer to what other analysis tools produce and probably more reflective of consumer experience, since we probably don't notice a few individual stray bright pixels, possibly due to compression but we do notice an average 64 pixels area that's bright. In the end, it seems like the whole ecosystem is a mess (unlike Dolby, CTA-861.3 Annex A says that MaxCLL is to be measured **per pixel**, not to average a 8x8 area) and it's just vibes.

E.g., I saw a video stream that said `Mastering display luminance: min: 0.0050 cd/m2, max: 4000 cd/m2, Maximum Content Light Level: 801 cd/m2`. When measured per pixel, I got CLLs that were often in the range of 1,000-4,000. So what about that 801? Then when using 8x8 method, CLL would top out at around 1,000.

With the "2021 LG OLED l Ink Art" example, the reference monitor used says 1000 cd/m2. Yes, we get ~4,700 MaxCLL BUT if you look at the whole graph, most of it tops out at around 1,000. So maybe that's closer to what the colorist saw. Because when using per pixel analysis, it was all over the place between 1,000 and 10,000. The colorist may not have noticed those spikes or regarded them as not noticeable if clipped.

### Chroma siting

Fallback handling when a video doesn't declare it [is a mess](https://academysoftwarefoundation.github.io/EncodingGuidelines/ChromaSiting.html#what-specifications-ask-for) that I've decided not to deal with and just use "left" in that case. Which can have a small impact.

Tools I've compared to (FFmpeg, Natron) don't respect declared siting at all but at least in FFmpeg, it's configurable. The following table is CLL from before I migrated to the 8x8 block Spline36 upsampling strategy to match Dolby's approach. For Natron, I piped raw input (with YCbCr settings `Rec.2020` and `Video`) through expressions `m1=0.1593017578125; m2=78.84375; c1=0.8359375; c2=18.8515625; c3=18.6875; e=pow(r,1/m2); 10000*pow(max(e-c1,0)/(c2-c3*e),1/m1)` and `max(r, max(g, b))`.

| Upsampling method | Frame 156 | Frame 180 |
|---|---|---|
| d_hydra (bilinear, using the siting the file declares) | **804** | 773 |
| FFmpeg nearest-neighbour | **784** | 777 |
| FFmpeg bilinear, default siting | 719 | **777** |
| FFmpeg bilinear, siting the file declares | 741 | **765** |
| FFmpeg bicubic, default siting | 744 | **802** |
| FFmpeg bicubic, siting the file declares | 754 | **785** |
| Natron | 763 | **823** |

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
