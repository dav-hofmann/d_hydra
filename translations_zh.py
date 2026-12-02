"""Chinese translations, keyed by the original English text."""

ZH = {
    # Plotting
    "\n[Done] Chart saved to: {}": "\n[完成] 图表已保存至: {}",
    "Failed to parse CSV: {}": "解析 CSV 失败: {}",

    # CLI
    "Analyze brightness, gamut and APL of HDR (PQ) videos.": "分析 HDR (PQ) 视频的亮度、色域和 APL。",
    "Treat input as an existing analysis CSV and only generate the chart": "将输入视为已有的分析 CSV，仅生成图表",
    "Sampling interval: every frame (very slow), once per second, or once every 2 seconds (default: %(default)s)":
        "采样间隔: 逐帧 (极慢)、1秒/次 或 2秒/次 (默认: %(default)s)",
    "Analyze all 8.3 million pixels per frame instead of every other pixel (slower)":
        "全像素分析 (830万像素/帧)，而非隔点采样 (速度较慢)",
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
    "\n>>> Starting analysis: {}": "\n>>> 开始分析: {}",
    "    Mode: native {}x{} {}": "    模式: {}x{} 原生 {}",
    "(subsampled)": "(隔点采样)",
    "(full pixel)": "(全像素)",
    "\rProgress: [{progress:>5.1f}%] | Time: {time:>6.1f}s | Peak: {peak:>5.0f} nits":
        "\r进度: [{progress:>5.1f}%] | Time: {time:>6.1f}s | Peak: {peak:>5.0f} nits",
    "\n\nAnalysis complete! CSV saved.\nGenerating chart...": "\n\n分析完成！CSV 已保存。\n正在生成图表...",
}
