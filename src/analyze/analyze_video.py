import sys
import os
import subprocess
import json
import re
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import chain
import numpy as np
import psutil

from i18n.i18n import _
from analyze.analyze_frame import analyze_yuv
from analyze.cm_analyze import cm_analyze_frame
from analyze.media import describe_letterboxes, describe_mastering_display, detect_crop, find_keyframe, pad_to_16_9, get_subprocess_options
from analyze.yuv import CHROMA_SITING, chroma_taps


def pick_worker_count(width, height):
    """Number of frames to analyze concurrently, bounded by available RAM and CPU count"""
    RAM_BUDGET_FRACTION = 0.75

    # Each in-flight frame holds its raw 10-bit 4:2:0 buffer
    frame_cost = width * height * 3
    budget = psutil.virtual_memory().available * RAM_BUDGET_FRACTION

    return max(1, min(os.cpu_count() or 1, int(budget // frame_cost)))


def analyze_video(v_path, per_second=False, autocrop=False, cm_analyze=None):
    """Return rows of [time, peak, avg, r709, rp3, r2020, beyond709, d65_dist] per sampled frame,
    and a dict of descriptive video metadata.
    With the path of Dolby's cm_analyze, peak and avg are its per-frame MaxCLL and MaxFALL instead."""
    startupinfo, env = get_subprocess_options()

    # Get duration, resolution, frame rate, chroma siting and the first frame's HDR metadata
    probe_cmd = ['ffprobe', '-v', '0', '-select_streams', 'v:0', '-read_intervals', '%+#1',
                 '-show_entries', 'stream=width,height,avg_frame_rate,chroma_location,start_time:format=duration,start_time:frame_side_data',
                 '-of', 'json', v_path]
    probe = json.loads(subprocess.check_output(
        probe_cmd, startupinfo=startupinfo, env=env))
    total_duration = float(probe['format']['duration'])
    stream = probe['streams'][0]
    width, height = stream['width'], stream['height']
    frame_rate = Fraction(stream['avg_frame_rate'])
    container_start = float(probe['format'].get('start_time', 0))
    video_start = float(stream.get(
        'start_time', container_start)) - container_start
    # 'left' is the 4:2:0 default when unspecified
    siting_x, siting_y = CHROMA_SITING.get(
        stream.get('chroma_location'), CHROMA_SITING['left'])

    # Letterboxes are either cropped (opt-in) or the frame is padded to 16:9 for the spec's full-frame MaxFALL
    crop = pad = None
    if autocrop:
        print(_(">>> Detecting possibly necessary crop..."))
        crop = detect_crop(v_path, width, height,
                           total_duration, startupinfo, env)
    else:
        pad = pad_to_16_9(width, height)

    metadata = {"Resolution": f"{width}x{height}"}
    if crop:
        crop_w, crop_h, crop_x, crop_y = crop
        metadata["Crop"] = (f"B={height - crop_h - crop_y}, T={crop_y}, "
                            f"R={width - crop_w - crop_x}, L={crop_x}")
    elif autocrop:
        metadata["Crop"] = "none"
    if pad:
        metadata["Padded to 16:9"] = "{}x{}".format(*pad[:2])
    first_frame = next(iter(probe.get('frames', [])), {})
    metadata["Mastering Display"] = describe_mastering_display(
        first_frame.get('side_data_list', [])) or "Color space unknown"

    # Build FFmpeg command
    # Raw YUV is converted to RGB by analyze_yuv, as swscale's limited-range conversion reads ~2% low in nits.
    # The conversion always assumes HDR10 (BT.2020 NCL, limited range) in case of missing/incorrect stream tags.
    filters = []
    if crop:
        filters.append("crop={}:{}:{}:{}".format(*crop))
        width, height = crop[:2]

    def ffmpeg_cmd(vf, input_args=(), output_args=()):
        vf = [*vf, *filters]
        return ['ffmpeg', '-hide_banner', '-nostats', '-loglevel', 'level+info', '-hwaccel', 'auto', *input_args, '-i', v_path, *(['-vf', ','.join(vf)] if vf else []),
                *output_args, '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', 'pipe:1']

    # The video is decoded as segments in parallel, as a single FFmpeg process is the bottleneck.
    # Segments start exactly at keyframes: containers without a seek index (e.g. MPEG-TS) make -ss land on
    # arbitrary packets, and frames decoded from there until the next keyframe reference missing pictures.
    # Seeks are by decode timestamp, which precedes a keyframe's presentation timestamp when there are
    # B-frames, so segments seek ahead of the keyframe and trim everything before it.
    MAX_SEGMENTS = 4
    SEEK_PREROLL = 2
    # Keeps timestamp rounding from dropping the keyframe
    TRIM_MARGIN = 0.001
    analysis_duration = total_duration if per_second else total_duration - video_start
    total_frames = round(analysis_duration * (1 if per_second else frame_rate))
    segment_count = max(1, min(MAX_SEGMENTS, psutil.cpu_count(
        logical=False) or 1, total_frames))
    targets = [container_start + total_duration * i /
               segment_count for i in range(1, segment_count)]
    with ThreadPoolExecutor(max_workers=max(1, len(targets))) as pool:
        keyframes = list(pool.map(lambda t: find_keyframe(
            v_path, t, startupinfo, env), targets))

    # fps=1 samples on whole seconds relative to the container start; full analysis counts frames from the video start.
    # FFmpeg trim still uses container-relative timestamps, shifted by the seek time after a seek.
    segments = [(0, None, None)]
    for keyframe in keyframes:
        if keyframe is None:
            continue
        keyframe -= container_start
        start = math.ceil(keyframe) if per_second else round(
            (keyframe - video_start) * frame_rate)
        if segments[-1][0] < start < total_frames:
            segments.append(
                (start, keyframe, max(0, math.floor(keyframe - SEEK_PREROLL))))

    cmds = []
    for i, (start, keyframe, seek) in enumerate(segments):
        vf, input_args, output_args = (["fps=1"] if per_second else []), (), ()
        # Don't let the muxer insert copies before a late video start or a trimmed segment.
        if not per_second or keyframe is not None:
            output_args = ['-fps_mode', 'passthrough']
        if keyframe is not None:
            input_args = ['-ss', str(seek)]
            vf = [f"trim=start={keyframe - seek - TRIM_MARGIN:.6f}",
                  *([f"fps=1:start_time={start - seek}"] if per_second else [])]
        if i + 1 < len(segments):
            output_args = [*output_args, '-frames:v',
                           str(segments[i + 1][0] - start)]
        cmds.append(ffmpeg_cmd(vf, input_args, output_args))

    chroma_w, chroma_h = (width + 1) // 2, (height + 1) // 2
    luma_px, chroma_px = width * height, chroma_w * chroma_h
    frame_bytes = (luma_px + 2 * chroma_px) * 2
    taps_y = chroma_taps(height, siting_y)
    taps_x = chroma_taps(width, siting_x)

    # Letterboxes are black (0 nits, counted as Rec.709), so they're accounted for without processing them
    picture_fraction = luma_px / (pad[0] * pad[1]) if pad else 1.0

    def analyze(data):
        raw = np.frombuffer(data, dtype=np.uint16)
        # Optimizing when cm_analyze is used by not calculating peak/avg would be quite a bit more code and have negligible runtime impact, so we don't do it.
        peak, avg, r709, rp3, r2020, beyond, dist = analyze_yuv(
            raw[:luma_px].reshape(height, width),
            raw[luma_px:luma_px + chroma_px].reshape(chroma_h, chroma_w),
            raw[luma_px + chroma_px:].reshape(chroma_h, chroma_w),
            taps_y, taps_x)
        if cm_analyze:
            peak, avg = cm_analyze_frame(
                cm_analyze, data, width, height, startupinfo, env)
        return (peak, avg * picture_fraction, 1 - (1 - r709) * picture_fraction,
                rp3 * picture_fraction, r2020 * picture_fraction, beyond, dist * picture_fraction)

    t_step = 1.0 if per_second else float(1 / frame_rate)

    max_in_flight = pick_worker_count(width, height)
    # Leave a bit of headroom. Doesn't really impact performance but leaves the OS more responsive, particularly with cm_analyze.
    max_in_flight = max_in_flight - 1 if max_in_flight >= 8 else max_in_flight
    # print("Number of threads: " + str(max_in_flight))

    print(_(">>> Starting analysis: {}").format(os.path.basename(v_path)))
    if crop or pad:
        print(_("    Native resolution: {}x{}").format(
            stream['width'], stream['height']))
    else:
        print(_("    Processing at native resolution ({}x{})").format(
            stream['width'], stream['height']))
    if crop:
        print(_("    Cropped letterboxes: {}x{} ({} removed)").format(
            *crop[:2], describe_letterboxes(crop, stream['width'], stream['height'])))
    if pad:
        pad_w, pad_h, pad_x, pad_y = pad
        print(_("    Padded to 16:9: {}x{} ({} added)").format(
            pad_w, pad_h, describe_letterboxes((width, height, pad_x, pad_y), pad_w, pad_h)))
    if cm_analyze:
        print(_("    Peak/Avg measured per frame by: {}").format(cm_analyze))
    print("-" * 60)

    # In-flight frames are bounded by available RAM because each one holds its buffers.
    # Slots are freed on completion rather than collection, so one segment can't starve the others.
    slots = threading.Semaphore(max_in_flight)
    progress_lock = threading.Lock()
    done_count = 0

    # Set on interruption so readers stop and their FFmpeg processes are killed
    stop = threading.Event()
    procs = []

    # FFmpeg tags each log line with its level, so only warnings and errors are forwarded.
    # The hwaccel outcome is logged at info level. Lines are deduplicated across segments.
    FORWARDED_LEVELS = ('[warning]', '[error]', '[fatal]', '[panic]')
    HW_FALLBACK_MARKERS = ('Auto hwaccel disabled',
                           'hwaccel initialisation returned error')
    seen_logs = set()
    hw_fallback_logged = False
    log_forwarded = False

    def forward_log(stderr):
        nonlocal hw_fallback_logged, log_forwarded
        for raw_line in stderr:
            # Errors caused by aborting (e.g. broken pipes) are just noise
            if stop.is_set():
                continue
            line = raw_line.decode(errors='replace').rstrip()
            is_fallback = any(marker in line for marker in HW_FALLBACK_MARKERS)
            is_forwarded = any(level in line for level in FORWARDED_LEVELS)
            if not (is_fallback or is_forwarded):
                continue

            key = re.sub(r' @ 0x[0-9a-f]+', '', line)
            with progress_lock:
                if key in seen_logs:
                    continue
                seen_logs.add(key)

                if is_forwarded:
                    if not log_forwarded:
                        log_forwarded = True
                        print(_("    Forwarding ffmpeg warnings/errors (each is only logged once, might actually occur many times)..."),
                              file=sys.stderr, flush=True)
                    print(line, file=sys.stderr, flush=True)
                if is_fallback and not hw_fallback_logged:
                    hw_fallback_logged = True
                    print(_("    ffmpeg fell back to software decoding"), flush=True)

    def on_done(future):
        nonlocal done_count
        slots.release()
        if stop.is_set() or future.cancelled() or future.exception():
            return

        # Progress bar
        with progress_lock:
            done_count += 1
            time = done_count * t_step
            progress = min(100.0, time / analysis_duration * 100)
            sys.stdout.write(_("\rProgress: [{progress:>5.1f}%] | Time: {time:>6.1f}s | Peak: {peak:>5.0f} nits")
                             .format(progress=progress, time=time, peak=future.result()[0]))
            sys.stdout.flush()

    def read_segment(cmd):
        futures = []
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, startupinfo=startupinfo, env=env) as proc:
            procs.append(proc)
            # stderr is drained concurrently so a full pipe can't block FFmpeg
            log_thread = threading.Thread(
                target=forward_log, args=(proc.stderr,))
            log_thread.start()

            # The log thread must finish before Popen's exit closes the pipes
            completed = False
            try:
                while not stop.is_set() and (data := proc.stdout.read(frame_bytes)):
                    slots.acquire()
                    if stop.is_set():
                        break
                    future = pool.submit(analyze, data)
                    future.add_done_callback(on_done)
                    futures.append(future)
                completed = not stop.is_set()
            finally:
                if not completed:
                    proc.kill()
                log_thread.join()
        return futures

    # Frames are analyzed in worker threads (the numba kernel releases the GIL) while the next ones are read
    with ThreadPoolExecutor(max_workers=max_in_flight) as pool, ThreadPoolExecutor(max_workers=len(cmds)) as readers:
        reader_futures = [readers.submit(read_segment, cmd) for cmd in cmds]
        try:
            segments = [f.result() for f in reader_futures]
        except BaseException:
            stop.set()
            # Wakes readers waiting for a slot
            slots.release(len(cmds))
            for proc in procs:
                proc.kill()
            pool.shutdown(wait=False, cancel_futures=True)
            raise

    results = [[i * t_step, *future.result()]
               for i, future in enumerate(chain.from_iterable(segments))]

    return results, metadata
