import os
import re
import shutil
import subprocess
import sys
import tempfile

NAME = "cm_analyze"


def find_cm_analyze():
    """Path of Dolby's cm_analyze from PATH, the working directory or the application's directory, or None"""
    app_dir = os.path.dirname(sys.executable if getattr(
        sys, 'frozen', False) else os.path.abspath(sys.argv[0]))
    return shutil.which(NAME) or shutil.which(NAME, path=os.pathsep.join([os.getcwd(), app_dir]))


def cm_analyze_frame(cm_path, data, width, height, startupinfo=None, env=None):
    """Return (MaxCLL, MaxFALL) of one raw yuv420p10le HDR10 frame as computed by cm_analyze -b"""
    with tempfile.TemporaryDirectory(prefix="d_hydra_cm_") as tmp:
        # cm_analyze rejects single-frame inputs and only reads raw files as numbered image sequences
        for i in range(2):
            with open(os.path.join(tmp, f"f{i:04}.yuv"), "wb") as f:
                f.write(data)

        # Hiding all CUDA devices forces the CPU path, as cm_analyze has no option for it. We do this because CUDA is much slower and easily runs out of VRAM.
        cm_env = {**(os.environ if env is None else env),
                  "CUDA_VISIBLE_DEVICES": ""}

        # Frames are measured in parallel, so each process gets a single thread
        out = subprocess.run(
            [cm_path, "--source-format", f"pq ycbcr2020 video bt2020 {width}x{height} 10bit le 420p 0-1",
             "-b", "-t", "1", os.path.join(tmp, "f####.yuv"), "-"],
            capture_output=True, text=True, check=True, startupinfo=startupinfo, env=cm_env).stdout

    # With "-" as output, a summary instead of the XML is printed
    max_cll = re.search(r"^MaxCLL: (\S+)", out, re.M)
    max_fall = re.search(r"^MaxFALL: (\S+)", out, re.M)
    if not (max_cll and max_fall):
        raise RuntimeError(f"Unexpected {NAME} output:\n{out}")
    return float(max_cll[1]), float(max_fall[1])
