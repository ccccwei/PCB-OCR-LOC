#!/bin/bash
# 立创商城爬虫启动脚本

# ========== 配置参数 ==========
KEYWORD="STM32F103"
PAGES=5
# ==============================

# 输出目录按关键词命名
OUTPUT_DIR="lcsc_images/$KEYWORD"

# 创建输出目录
mkdir -p "$OUTPUT_DIR"
echo "输出目录: $OUTPUT_DIR"

# 检查依赖
if ! python -c "import playwright" 2>/dev/null; then
    echo "正在安装 playwright..."
    pip install playwright requests
    playwright install chromium
fi

# 运行爬虫
echo "开始爬取: $KEYWORD (共 $PAGES 页)"
python lcsc_scraper.py "$KEYWORD" -p "$PAGES" -o "$OUTPUT_DIR"
