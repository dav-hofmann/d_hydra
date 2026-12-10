"""Chinese translations, keyed by the original English text."""

ZH = {
    # Plotting
    "\n[Done] Chart saved to: {}": "\n[完成] 图表已保存至: {}",
    "Failed to parse CSV: {}": "解析 CSV 失败: {}",
    "    Forwarding ffmpeg warnings/errors (each is only logged once, might actually occur many times)...": "    转发 ffmpeg 警告/错误（每条只记录一次，可能实际上发生多次）...",
    "    ffmpeg fell back to software decoding": "    ffmpeg 回退至软件解码",

    # CLI
    "Analyze brightness, gamut and APL of HDR (PQ) videos.": "分析 HDR (PQ) 视频的亮度、色域和 APL。",
    "Treat input as an existing analysis CSV and only generate the chart": "将输入视为已有的分析 CSV，仅生成图表",
    "Sample once per second instead of every frame (faster)":
        "每秒采样一次，而非逐帧分析 (速度更快)",
    "Crop letterboxes instead of padding to 16:9 (not standards conform)":
        "裁剪黑边，而非填充至 16:9 (不符合标准)",
    "Chart width and height in pixels, and DPI (default: %(default)s)":
        "图表宽度和高度 (像素) 及 DPI (默认: %(default)s)",
    "Measure per-frame Peak/Avg (MaxCLL/MaxFALL) with Dolby's cm_analyze from PATH, the working directory or the application's directory (much slower)":
        "使用 PATH、工作目录或程序目录中的杜比 cm_analyze 逐帧测量峰值/平均亮度 (MaxCLL/MaxFALL) (速度慢得多)",
    "cm_analyze was not found in PATH, the working directory or the application's directory!":
        "在 PATH、工作目录或程序目录中均未找到 cm_analyze！",
    "cm_analyze sends unknown data to Dolby, so we block it. But we can only do that on Windows and Linux ({})":
        "cm_analyze 会向杜比发送未知数据，因此我们会阻止它。但我们只能在 Windows 和 Linux ({}) 上做到这一点",
    "Please run in an elevated terminal (as administrator), so cm_analyze can be blocked from sending data to Dolby with a firewall rule.":
        "请在提升权限的终端 (以管理员身份) 中运行，以便通过防火墙规则阻止 cm_analyze 向杜比发送数据。",
    "--plot-size values must be positive": "--plot-size 的值必须为正数",
    "HDR video file, or CSV file with --plot-only": "HDR 视频文件，或配合 --plot-only 使用的 CSV 文件",
    "File not found: {}": "文件不存在: {}",
    "A CSV file can only be used with --plot-only. Please provide a video file.": "CSV 文件只能配合 --plot-only 使用！请提供视频文件。",

    # FFmpeg check
    "FFmpeg was not found!\n\n"
    "This software relies on FFmpeg for video decoding.\n"
    "Please make sure FFmpeg is installed and its bin directory is added to the PATH environment variable.":
        "系统未检测到 FFmpeg！\n\n"
        "本软件依赖 FFmpeg 进行视频解码。\n"
        "请确保您已下载 FFmpeg 并将其 bin 目录添加到了系统的环境变量 (PATH) 中。",


    # Analysis progress
    ">>> Detecting possibly necessary crop...": ">>> 检测可能需要的裁剪...",
    ">>> Starting analysis: {}": "\n>>> 开始分析: {}",
    "    Native resolution: {}x{}": "    原生分辨率: {}x{}",
    "    Processing at native resolution ({}x{})": "    以原生分辨率处理 ({}x{})",
    "    Cropped letterboxes: {}x{} ({} removed)": "    已裁剪黑边: {}x{} (移除 {})",
    "    Padded to 16:9: {}x{} ({} added)": "    已填充至 16:9: {}x{} (添加 {})",
    "    Peak/Avg measured per frame by: {}": "    逐帧测量峰值/平均亮度: {}",
    "    Falling back to software decoding": "    回退至软件解码",
    "Forwarding ffmpeg warnings/errors...": "转发 ffmpeg 警告/错误...",
    "top": "上",
    "bottom": "下",
    "left": "左",
    "right": "右",
    "\rProgress: [{progress:>5.1f}%] | Time: {time:>6.1f}s | Peak: {peak:>5.0f} nits":
        "\r进度: [{progress:>5.1f}%] | Time: {time:>6.1f}s | Peak: {peak:>5.0f} nits",
    "\n\nAnalysis complete! CSV saved.\nGenerating chart...": "\n\n分析完成！CSV 已保存。\n正在生成图表...",
    "\n\nAborting...": "\n\n正在中止...",
}
