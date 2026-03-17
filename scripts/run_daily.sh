#!/bin/bash
# 每日排程腳本 — 抓取最新交易資料並更新預測

echo "=== 每日資料更新開始 ==="
echo "$(date)"

# 抓取最新資料
python -c "from src.data_fetcher import *; print('TODO: implement daily fetch')"

# 清洗與合併
python -c "from src.data_processor import *; print('TODO: implement daily process')"

echo "=== 每日資料更新完成 ==="
