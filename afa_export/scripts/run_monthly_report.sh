#!/bin/bash
# 月報產生腳本 — 產生 PDF 格式月報

echo "=== 月報產生開始 ==="
echo "$(date)"

python -c "from app.report_generator import *; print('TODO: implement monthly report')"

echo "=== 月報產生完成 ==="
