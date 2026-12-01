import sys, os, csv, subprocess, traceback
import locale
import shutil
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import matplotlib.pyplot as plt

from translations_zh import ZH

# --- i18n ---
def _system_is_chinese():
    # POSIX precedence order first, then the process locale (covers Windows)
    candidates = [os.environ.get(var) for var in ("LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG")]
    candidates.append(locale.getlocale()[0])
    lang = next((c for c in candidates if c), "").lower()
    return lang.startswith("zh") or "chinese" in lang

_TRANSLATIONS = ZH if _system_is_chinese() else {}

def _(text):
    return _TRANSLATIONS.get(text, text)

# --- Core color science constants ---
# Rec.2020 to XYZ conversion matrix
M_2020_to_XYZ = np.array([
    [0.636958, 0.144617, 0.168881],
    [0.262700, 0.677998, 0.059302],
    [0.049461, 0.028665, 1.092973]
])
# Rec.2020 luminance coefficients
Y_COEFF = np.array([0.262700, 0.677998, 0.059302])

# Gamut primaries (CIE xy)
GAMUT_709 = np.array([[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]])
GAMUT_P3  = np.array([[0.68, 0.32], [0.265, 0.69], [0.15, 0.06]])

# PQ EOTF Constants (ST 2084)
m1, m2 = 2610./16384., 2523./4096.*128.
c1, c2, c3 = 3424./4096., 2413./4096.*32., 2392./4096.*32.

def pq_eotf(norm_val):
    """Convert a normalized PQ signal (0-1) to linear light (0-1)"""
    val = np.power(np.maximum(norm_val, 0), 1.0/m2)
    num = np.maximum(val - c1, 0)
    den = c2 - c3 * val
    return np.power(num / den, 1.0/m1)

def pq_inverse(nits):
    """Convert nits to a PQ signal value (only used for plot axes)"""
    y = np.clip(nits / 10000.0, 1e-10, 1.0)
    v = np.power(y, m1)
    return np.power((c1 + c2 * v) / (1 + c3 * v), m2)

def is_in_gamut(xy, vertices):
    """Check whether xy coordinates lie inside the given gamut triangle (barycentric method)"""
    a, b, c = vertices
    v0, v1, v2 = c - a, b - a, xy - a
    invDenom = 1.0 / (np.dot(v0, v0) * np.dot(v1, v1) - np.dot(v0, v1) * np.dot(v0, v1))
    u = (np.dot(v1, v1) * np.sum(v2 * v0, axis=1) - np.dot(v0, v1) * np.sum(v2 * v1, axis=1)) * invDenom
    v = (np.dot(v0, v0) * np.sum(v2 * v1, axis=1) - np.dot(v0, v1) * np.sum(v2 * v0, axis=1)) * invDenom
    return (u >= 0) & (v >= 0) & (u + v <= 1)

# --- Plotting ---
def plot_from_csv(csv_path):
    try:
        data = np.genfromtxt(csv_path, delimiter=',', skip_header=1)
        if data.ndim == 1: data = data.reshape(1, -1)
        t, peak, avg, r709, rp3, r2020 = data.T
        
        # No global sharex=True: plots 1 and 2 use time on the X axis, plot 3 uses APL percentage
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 13))
        ax2.sharex(ax1) # Only plot 2 shares plot 1's time axis
        plt.setp(ax1.get_xticklabels(), visible=False) # Hide plot 1's tick labels for tidiness
        plt.subplots_adjust(hspace=0.2)
        fig.suptitle(f"HDR Analysis: {os.path.basename(csv_path)}", fontsize=12)

        # Plot 1: brightness (PQ axis)
        y_ticks = [0, 0.1, 1, 10, 50, 100, 203, 500, 1000, 4000, 10000]
        ax1.plot(t, [pq_inverse(p) for p in peak], color='#FF8C00', lw=0.8, label='Peak (Nits)')
        ax1.plot(t, [pq_inverse(a) for a in avg], color='#1E90FF', lw=0.8, label='Avg (Nits)')
        ax1.set_yticks([pq_inverse(y) for y in y_ticks])
        ax1.set_yticklabels(y_ticks)
        ax1.set_ylim(0, 1)
        ax1.set_ylabel('Brightness (Nits)')
        ax1.grid(True, alpha=0.2)
        ax1.legend(loc='upper right')

        # Four brightness statistics (bottom right)
        max_cll = np.max(peak)
        ave_cll = np.mean(peak)
        max_fall = np.max(avg)
        ave_fall = np.mean(avg)
        
        stats_text = (f"MaxCLL: {max_cll:.0f} nits\n"
                      f"AveCLL: {ave_cll:.0f} nits\n"
                      f"MaxFALL: {max_fall:.0f} nits\n"
                      f"AveFALL: {ave_fall:.0f} nits")
        
        ax1.text(0.99, 0.04, stats_text, transform=ax1.transAxes,
                 fontsize=10, verticalalignment='bottom', horizontalalignment='right',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='#CCCCCC'))

        # Plot 2: gamut ratio
        ax2.stackplot(t, r709, rp3, r2020, colors=['#BBBBBB', '#F4D03F', '#E74C3C'], 
                      labels=['Rec.709', 'P3 (outside 709)', 'Rec.2020 (outside P3)'])
        ax2.set_ylim(0, 1)
        ax2.set_ylabel('Gamut Ratio')
        ax2.set_xlabel('Time (s)')
        ax2.legend(loc='lower left')
        
        # --- Plot 3: APL percentage histogram (always uses PQ code values, method 2) ---
        apl_data = np.array([pq_inverse(a) for a in avg]) * 100.0
        apl_xlabel = 'APL (%)'
            
        # Histogram (X axis 0-100%, 100 bins)
        ax3.hist(apl_data, bins=100, range=(0, 100), color='#32CD32', alpha=0.7, edgecolor='white', linewidth=0.5)
        ax3.set_xlim(0, 100)
        ax3.set_xlabel(apl_xlabel)
        ax3.set_ylabel('Frame Count')
        ax3.grid(True, alpha=0.2)
        
        # Mean and median statistics (bottom right)
        mean_apl = np.mean(apl_data)
        median_apl = np.median(apl_data)
        
        stats_text_apl = (f"Average APL: {mean_apl:.2f}%\n"
                          f"Median APL: {median_apl:.2f}%")
        
        ax3.text(0.99, 0.04, stats_text_apl, transform=ax3.transAxes,
                 fontsize=10, verticalalignment='bottom', horizontalalignment='right',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='#CCCCCC'))
        
        save_img = csv_path.replace('.csv', '.png')
        plt.savefig(save_img, dpi=150)
        plt.close(fig)
        print(_("\n[Done] Chart saved to: {}").format(save_img))
    except Exception as e:
        messagebox.showerror(_("Plot Error"), _("Failed to parse CSV: {}").format(e))

# --- Core analysis logic ---
def run_main():
    root = tk.Tk(); root.withdraw()
    
    # 1. Mode selection
    choice = messagebox.askyesnocancel(_("HDR Analyzer Pro"),
                                       _("Yes: Analyze a new video\nNo: Plot from an existing CSV only\nCancel: Exit"))
    if choice is None: return 
    
    if choice is False: # Plot only
        c_path = filedialog.askopenfilename(title=_("Select CSV File"), filetypes=[(_("CSV Files"), "*.csv")])
        if c_path: 
            plot_from_csv(c_path)
        return

    # 2. Video analysis settings
    v_path = filedialog.askopenfilename(title=_("Select HDR Video (4K)"),
                                        filetypes=[(_("Video Files"), "*.mkv *.mp4 *.mov *.ts"), (_("All Files"), "*.*")])
    if not v_path: return
    if v_path.lower().endswith('.csv'):
        messagebox.showerror(_("Error"), _("A CSV file cannot be selected here! Please select a video file.")); return
    
    # --- FFmpeg dependency check ---
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        messagebox.showerror(
            _("Missing Dependency"),
            _("FFmpeg was not found!\n\n"
              "This software relies on FFmpeg for video decoding.\n"
              "Please make sure FFmpeg is installed and its bin directory is added to the PATH environment variable.")
        )
        return

    from tkinter import simpledialog

    # Parameter 1: sampling interval
    sample_mode = simpledialog.askstring(_("Step 1/2: Sampling Interval"),
                                       _("1: Every frame (very slow)\n2: Once per second (recommended)\n3: Once every 2 seconds"), initialvalue="2")
    fps_val = {"1": "0", "2": "1", "3": "0.5"}.get(sample_mode, "1")

    # Parameter 2: subsampling (speed optimization)
    use_subsample = messagebox.askyesno(_("Step 2/2: Speed Optimization"),
                                      _("Enable subsampling?\n\n"
                                        "[Yes]: Read 4K, then sample every other pixel (equivalent to 1080p data volume).\n"
                                        "   Pros: 4x faster, no interpolation ringing, accurate peak brightness.\n\n"
                                        "[No]: Full-pixel analysis (8.3 million pixels/frame).\n"
                                        "   Pros: Maximum data density.\n"
                                        "   Cons: Slower."))

    try:
        # Hide console window on Windows (STARTUPINFO only exists there)
        startupinfo = None
        if sys.platform == "win32":
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        
        # Get duration
        dur_cmd = ['ffprobe', '-v', '0', '-show_entries', 'format=duration', '-of', 'csv=p=0', v_path]
        total_duration = float(subprocess.check_output(dur_cmd, startupinfo=startupinfo).decode().strip())
        
        # Build FFmpeg command
        filters = [f"pad=3840:2160:(ow-iw)/2:(oh-ih)/2:black"]
        if fps_val != "0": filters.insert(0, f"fps={fps_val}")
        
        cmd = ['ffmpeg', '-i', v_path, '-vf', ",".join(filters), '-pix_fmt', 'gbrp10le', '-f', 'rawvideo', 'pipe:1']
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, startupinfo=startupinfo)
        
        # 4K 10bit buffer size
        width_4k, height_4k = 3840, 2160
        frame_bytes = width_4k * height_4k * 3 * 2
        
        results = []
        idx = 0
        t_step = 1.0 if fps_val=="1" else (2.0 if fps_val=="0.5" else 0.0416)

        print(_("\n>>> Starting analysis: {}").format(os.path.basename(v_path)))
        print(_("    Mode: native 4K {}").format(_("(subsampled)") if use_subsample else _("(full pixel)")))
        print("-" * 60)

        while True:
            data = proc.stdout.read(frame_bytes)
            if not data: break
            
            # 1. Read raw 4K data
            raw = np.frombuffer(data, dtype=np.uint16).reshape((3, height_4k, width_4k))
            
            # 2. Sampling strategy
            if use_subsample:
                process_data = raw[:, ::2, ::2]
            else:
                process_data = raw

            # 3. Normalization & PQ conversion
            rgb = np.stack([process_data[2], process_data[0], process_data[1]], axis=-1).astype(np.float32) / 1023.0
            lin_rgb = pq_eotf(rgb)
            
            # 4. Brightness calculation (full frame, denominator includes black bars)
            nits_map = np.dot(lin_rgb, Y_COEFF) * 10000.0
            peak = np.max(nits_map)
            avg = np.mean(nits_map)
            
            # 5. Gamut calculation (two-stage noise rejection)
            total_px = nits_map.size
            
            mask_bright = nits_map >= 1.0
            bright_lin = lin_rgb[mask_bright]
            
            if bright_lin.size > 0:
                xyz = bright_lin @ M_2020_to_XYZ.T
                
                s = np.sum(xyz, axis=1, keepdims=True)
                confidence_mask = s.flatten() > 0.000
                
                s[s == 0] = 1e-6
                xy = xyz[:, :2] / s
                
                in_709 = is_in_gamut(xy, GAMUT_709)
                in_p3 = is_in_gamut(xy, GAMUT_P3)
                
                valid_in_709 = np.ones(len(xy), dtype=bool)
                valid_in_p3 = np.ones(len(xy), dtype=bool)
                
                valid_in_709[confidence_mask] = in_709[confidence_mask]
                valid_in_p3[confidence_mask] = in_p3[confidence_mask]
                
                c709 = np.sum(valid_in_709) + (total_px - bright_lin.shape[0])
                cp3 = np.sum(valid_in_p3 & ~valid_in_709)
                c2020 = bright_lin.shape[0] - np.sum(valid_in_p3)
                
                r709, rp3, r2020 = c709/total_px, cp3/total_px, c2020/total_px
            else:
                r709, rp3, r2020 = 1.0, 0.0, 0.0

            results.append([idx * t_step, peak, avg, r709, rp3, r2020])
            
            # Progress bar
            progress = (idx * t_step) / total_duration * 100
            sys.stdout.write(_("\rProgress: [{progress:>5.1f}%] | Time: {time:>6.1f}s | Peak: {peak:>5.0f} nits")
                             .format(progress=progress, time=idx * t_step, peak=peak))
            sys.stdout.flush() 
            idx += 1

        csv_fn = v_path + ".analysis.csv"
        with open(csv_fn, 'w', newline='') as f:
            csv.writer(f).writerows([['Time','Peak','Avg','R709','RP3','R2020']] + results)
        
        print(_("\n\nAnalysis complete! CSV saved.\nGenerating chart..."))
        plot_from_csv(csv_fn)

    except Exception:
        messagebox.showerror(_("Runtime Error"), traceback.format_exc())
    finally:
        root.destroy()

if __name__ == "__main__":
    run_main()
