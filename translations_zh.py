"""Chinese translations, keyed by the original English text."""

ZH = {
    # Plotting
    "\n[Done] Chart saved to: {}": "\n[完成] 图表已保存至: {}",
    "Plot Error": "绘图错误",
    "Failed to parse CSV: {}": "解析 CSV 失败: {}",

    # Mode selection
    "HDR Analyzer Pro": "HDR 分析仪 Pro",
    "Yes: Analyze a new video\nNo: Plot from an existing CSV only\nCancel: Exit":
        "点击【是 (Yes)】：分析新视频\n"
        "点击【否 (No)】：仅导入 CSV 绘图\n"
        "点击【取消】：退出",
    "Select CSV File": "选择 CSV 文件",
    "CSV Files": "CSV 文件",
    "Select HDR Video (4K)": "选择 HDR 视频 (4K)",
    "Video Files": "视频文件",
    "All Files": "所有文件",
    "Error": "错误",
    "A CSV file cannot be selected here! Please select a video file.": "不能选择 CSV 文件！请选择视频文件。",

    # FFmpeg check
    "Missing Dependency": "缺少核心依赖",
    "FFmpeg was not found!\n\n"
    "This software relies on FFmpeg for video decoding.\n"
    "Please make sure FFmpeg is installed and its bin directory is added to the PATH environment variable.":
        "系统未检测到 FFmpeg！\n\n"
        "本软件依赖 FFmpeg 进行视频解码。\n"
        "请确保您已下载 FFmpeg 并将其 bin 目录添加到了系统的环境变量 (PATH) 中。",

    # Analysis settings
    "Step 1/2: Sampling Interval": "步骤 1/2: 采样间隔",
    "1: Every frame (very slow)\n2: Once per second (recommended)\n3: Once every 2 seconds":
        "1: 逐帧 (极慢)\n2: 1秒/次 (推荐)\n3: 2秒/次",
    "Step 2/2: Speed Optimization": "步骤 2/2: 速度优化",
    "Enable subsampling?\n\n"
    "[Yes]: Read 4K, then sample every other pixel (equivalent to 1080p data volume).\n"
    "   Pros: 4x faster, no interpolation ringing, accurate peak brightness.\n\n"
    "[No]: Full-pixel analysis (8.3 million pixels/frame).\n"
    "   Pros: Maximum data density.\n"
    "   Cons: Slower.":
        "是否启用隔点采样 (Subsampling)?\n\n"
        "【是 (Yes)】: 读取4K后每隔1个点采一次样 (相当于1080P数据量)。\n"
        "   优点: 速度快4倍，无插值振铃，峰值亮度精准。\n\n"
        "【否 (No)】: 全像素分析 (830万像素/帧)。\n"
        "   优点: 数据密度最大。\n"
        "   缺点: 速度较慢。",

    # Analysis progress
    "\n>>> Starting analysis: {}": "\n>>> 开始分析: {}",
    "    Mode: native 4K {}": "    模式: 4K 原生 {}",
    "(subsampled)": "(隔点采样)",
    "(full pixel)": "(全像素)",
    "\rProgress: [{progress:>5.1f}%] | Time: {time:>6.1f}s | Peak: {peak:>5.0f} nits":
        "\r进度: [{progress:>5.1f}%] | Time: {time:>6.1f}s | Peak: {peak:>5.0f} nits",
    "\n\nAnalysis complete! CSV saved.\nGenerating chart...": "\n\n分析完成！CSV 已保存。\n正在生成图表...",
    "Runtime Error": "运行出错",
}
