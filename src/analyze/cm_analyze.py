import ctypes
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from contextlib import contextmanager

from i18n.i18n import _

NAME = "cm_analyze"
FIREWALL_RULE = "d_hydra: block cm_analyze network access"

# (AUDIT_ARCH, socket, io_uring_setup) syscall numbers
SECCOMP_ARCHES = {
    "x86_64": (0xC000003E, 41, 425),
    "aarch64": (0xC00000B7, 198, 425),
}


def _build_seccomp_filter():
    """BPF program that denies sockets other than AF_UNIX and io_uring (which can do networking without socket())"""
    arch, nr_socket, nr_io_uring_setup = SECCOMP_ARCHES[platform.machine()]
    LD_ABS, JEQ, JGE, RET = 0x20, 0x15, 0x35, 0x06
    ALLOW, DENY, KILL = 0x7FFF0000, 0x00050000 | 13, 0x80000000  # DENY fails with EACCES
    AF_UNIX = 1

    # (code, jump if true, jump if false, k), jumps are relative to the next instruction
    program = [
        (LD_ABS, 0, 0, 4),  # seccomp_data.arch
        (JEQ, 0, 8, arch),  # foreign ABIs (e.g. i386 via int 0x80) -> KILL
        (LD_ABS, 0, 0, 0),  # seccomp_data.nr
        (JGE, 5, 0, 0x40000000),  # x32 ABI -> DENY
        (JEQ, 4, 0, nr_io_uring_setup),  # -> DENY
        (JEQ, 0, 2, nr_socket),  # other syscalls -> ALLOW
        (LD_ABS, 0, 0, 16),  # seccomp_data.args[0] (domain), low 32 bits
        (JEQ, 0, 1, AF_UNIX),  # -> ALLOW, else DENY
        (RET, 0, 0, ALLOW),
        (RET, 0, 0, DENY),
        (RET, 0, 0, KILL),
    ]
    filter_buf = ctypes.create_string_buffer(
        b"".join(struct.pack("=HBBI", *ins) for ins in program))
    # struct sock_fprog
    fprog = struct.pack("@HP", len(program), ctypes.addressof(filter_buf))
    return filter_buf, ctypes.create_string_buffer(fprog)


# Everything is prepared before forking, so the child only has to call prctl
if sys.platform == "linux" and platform.machine() in SECCOMP_ARCHES:
    _libc = ctypes.CDLL(None, use_errno=True)
    _libc.prctl.argtypes = [ctypes.c_int, *[ctypes.c_ulong] * 4]
    _seccomp_filter, _seccomp_fprog = _build_seccomp_filter()


def _deny_network():
    """preexec_fn installing the seccomp filter, which can't be undone by the child and needs no privileges"""
    PR_SET_NO_NEW_PRIVS, PR_SET_SECCOMP, SECCOMP_MODE_FILTER = 38, 22, 2
    if (_libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0
            or _libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.addressof(_seccomp_fprog), 0, 0) != 0):
        raise OSError(ctypes.get_errno(),
                      "Failed to block network access for cm_analyze")


@contextmanager
def block_network(cm_path, startupinfo=None):
    """Make sure cm_analyze can't access the network while in this context, or raise RuntimeError with a message for the user"""
    if sys.platform == "linux":
        if platform.machine() not in SECCOMP_ARCHES:
            raise RuntimeError(_("cm_analyze sends unknown data to Dolby, so we block it. But we can only do that on Windows and Linux ({})").format(
                ", ".join(SECCOMP_ARCHES)))
        yield
        return

    if sys.platform != "win32":
        raise RuntimeError(_("cm_analyze sends unknown data to Dolby, so we block it. But we can only do that on Windows and Linux ({})").format(
            ", ".join(SECCOMP_ARCHES)))

    # Windows can only block per program with a firewall rule, which needs admin rights
    if not ctypes.windll.shell32.IsUserAnAdmin():
        raise RuntimeError(
            _("Please run in an elevated terminal (as administrator), so cm_analyze can be blocked from sending data to Dolby with a firewall rule."))

    netsh = ["netsh", "advfirewall", "firewall"]

    def delete_rule():
        subprocess.run([*netsh, "delete", "rule", f"name={FIREWALL_RULE}"],
                       capture_output=True, startupinfo=startupinfo)

    # Also removes leftovers from a run that was killed before it could clean up
    delete_rule()
    try:
        for direction in ("in", "out"):
            subprocess.run([*netsh, "add", "rule", f"name={FIREWALL_RULE}", f"dir={direction}", "action=block",
                            f"program={os.path.abspath(cm_path)}", "enable=yes", "profile=any"],
                           capture_output=True, check=True, startupinfo=startupinfo)
        yield
    finally:
        delete_rule()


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
            capture_output=True, text=True, check=True, startupinfo=startupinfo, env=cm_env,
            preexec_fn=_deny_network if sys.platform == "linux" else None).stdout

    # With "-" as output, a summary instead of the XML is printed
    max_cll = re.search(r"^MaxCLL: (\S+)", out, re.M)
    max_fall = re.search(r"^MaxFALL: (\S+)", out, re.M)
    if not (max_cll and max_fall):
        raise RuntimeError(f"Unexpected {NAME} output:\n{out}")
    return float(max_cll[1]), float(max_fall[1])
