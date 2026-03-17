"""
=============================================================================
 模組名稱：fetch_oncidium_fast
 檔案說明：文心蘭快速抓取腳本，針對 6 個品種代碼
           （FO331, FO333, FO335, FO336, FO339, FO361）分別以 CropCode
           做伺服器端篩選，比無篩選快約 40 倍。抓取完成後自動執行合併與處理管線。

 專案：台灣農糧產銷情勢預測系統
=============================================================================

Usage:
    py scripts/fetch_oncidium_fast.py
    py scripts/fetch_oncidium_fast.py --quarters 2   # 測試前 2 季
"""

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data_fetcher import (
    _fetch_paginated,
    _roc_date_param,
    _to_western_date,
    fetch_tap_data,
    fetch_town_crop,
    fetch_cost_data,
)

logger = logging.getLogger(__name__)

# 文心蘭所有品種碼
ONCIDIUM_CODES = ["FO331", "FO333", "FO335", "FO336", "FO339", "FO361"]


def fetch_oncidium_transactions_quarter(
    start: str, end: str
) -> pd.DataFrame:
    """
    以多個 CropCode 分別查詢文心蘭交易行情，合併結果並去重。

    Parameters
    ----------
    start : str
        起始日期 "YYYY-MM-DD"
    end : str
        結束日期 "YYYY-MM-DD"

    Returns
    -------
    pd.DataFrame
        合併去重後的交易行情資料
    """
    all_frames = []

    for code in ONCIDIUM_CODES:
        # 組裝 API 查詢參數（日期需轉為民國年格式）
        params = {
            "StartDate": _roc_date_param(start),
            "EndDate": _roc_date_param(end),
            "CropCode": code,
        }
        records = _fetch_paginated(config.FARM_TRANS_API, params, page_size=10000)

        if records:
            df = pd.DataFrame(records)
            # 客戶端篩選：只保留含「文心蘭」的作物
            if "作物名稱" in df.columns:
                df = df[df["作物名稱"].str.contains("文心蘭", na=False, regex=False)].copy()

            if not df.empty:
                # 民國年日期轉西元
                if "交易日期" in df.columns:
                    df["交易日期"] = df["交易日期"].apply(_to_western_date)

                # 數值欄位轉型
                for col in ["上價", "中價", "下價", "平均價", "交易量"]:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")

                all_frames.append(df)

    if not all_frames:
        return pd.DataFrame()

    # 合併所有品種碼的結果並去重
    merged = pd.concat(all_frames, ignore_index=True)
    merged = merged.drop_duplicates().reset_index(drop=True)
    return merged


def generate_quarters(start: str, end: str) -> list[tuple[str, str, str]]:
    """
    產生季度區間列表。

    Parameters
    ----------
    start : str
        起始日期 "YYYY-MM-DD"
    end : str
        結束日期 "YYYY-MM-DD"

    Returns
    -------
    list[tuple[str, str, str]]
        每個元素為 (label, start_date, end_date)
    """
    Q_BOUNDS = [
        (1, 1, 3, 31),
        (2, 4, 6, 30),
        (3, 7, 9, 30),
        (4, 10, 12, 31),
    ]
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")

    result = []
    for year in range(start_dt.year, end_dt.year + 1):
        for q_num, s_month, e_month, e_day in Q_BOUNDS:
            qs = datetime(year, s_month, 1)
            qe = datetime(year, e_month, e_day)
            if qe < start_dt or qs > end_dt:
                continue
            actual_start = max(qs, start_dt).strftime("%Y-%m-%d")
            actual_end = min(qe, end_dt).strftime("%Y-%m-%d")
            label = f"{year}Q{q_num}"
            result.append((label, actual_start, actual_end))
    return result


def main():
    """主程式：分季抓取文心蘭資料 → 合併 → 執行處理管線。"""
    parser = argparse.ArgumentParser(description="快速抓取文心蘭歷史資料")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default="2026-03-08")
    parser.add_argument("--quarters", type=int, default=0, help="只抓前 N 季（0=全部）")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    crop = "文心蘭"
    raw_dir = config.raw_dir_for(crop)
    raw_dir.mkdir(parents=True, exist_ok=True)
    quarters = generate_quarters(args.start, args.end)
    if args.quarters > 0:
        quarters = quarters[:args.quarters]

    total = len(quarters)
    print(f"\n{'='*60}")
    print(f"  快速抓取文心蘭（用 CropCode 伺服器端篩選）")
    print(f"  品種碼: {ONCIDIUM_CODES}")
    print(f"  範圍: {args.start} ~ {args.end}")
    print(f"  季度數: {total}")
    print(f"{'='*60}\n")

    # ---- Transactions（用 CropCode 篩選） ----
    print("--- 交易行情 (transactions) ---")
    for i, (label, q_start, q_end) in enumerate(quarters, 1):
        # Checkpoint: 已存在則跳過
        chunk_file = raw_dir / f"transactions_{crop}_{label}.csv"
        if chunk_file.exists():
            print(f"  [{i:2d}/{total}] {label} {q_start} ~ {q_end} ... 已存在，跳過")
            continue

        print(f"  [{i:2d}/{total}] 抓取 {label} {q_start} ~ {q_end} ... ", end="", flush=True)
        t0 = time.time()

        df = fetch_oncidium_transactions_quarter(q_start, q_end)

        elapsed = time.time() - t0

        if df.empty:
            print(f"0 筆 ({elapsed:.0f}s)")
        else:
            df.to_csv(chunk_file, index=False, encoding="utf-8-sig")
            print(f"{len(df):,} 筆 ({elapsed:.0f}s)")

    # ---- TAP Data（產銷履歷） ----
    print(f"\n--- 產銷履歷 (tap) ---")
    for i, (label, q_start, q_end) in enumerate(quarters, 1):
        chunk_file = raw_dir / f"tap_{crop}_{label}.csv"
        if chunk_file.exists():
            print(f"  [{i:2d}/{total}] {label} {q_start} ~ {q_end} ... 已存在，跳過")
            continue

        print(f"  [{i:2d}/{total}] 抓取 {label} {q_start} ~ {q_end} ... ", end="", flush=True)
        t0 = time.time()

        df = fetch_tap_data(crop, q_start, q_end)

        elapsed = time.time() - t0

        if df.empty:
            print(f"0 筆 ({elapsed:.0f}s)")
        else:
            df.to_csv(chunk_file, index=False, encoding="utf-8-sig")
            print(f"{len(df):,} 筆 ({elapsed:.0f}s)")

    # ---- TownCrop（農情調查，已有就跳過） ----
    existing_town = list(raw_dir.glob(f"town_crop_{crop}_*.csv"))
    if existing_town:
        print(f"\n--- 農情調查: 已存在 {existing_town[0].name}，跳過 ---")
    else:
        print(f"\n--- 農情調查 (town_crop) ---")
        start_year = datetime.strptime(args.start, "%Y-%m-%d").year
        end_year = datetime.strptime(args.end, "%Y-%m-%d").year
        roc_years = range(start_year - 1911, end_year - 1911 + 1)

        town_frames = []
        for roc_year in roc_years:
            print(f"  民國 {roc_year} 年 ... ", end="", flush=True)
            t0 = time.time()
            df = fetch_town_crop(crop, roc_year)
            elapsed = time.time() - t0
            print(f"{len(df):,} 筆 ({elapsed:.0f}s)")
            if not df.empty:
                town_frames.append(df)

        if town_frames:
            town_all = pd.concat(town_frames, ignore_index=True).drop_duplicates().reset_index(drop=True)
            filename = f"town_crop_{crop}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            town_all.to_csv(raw_dir / filename, index=False, encoding="utf-8-sig")
            print(f"  合計: {len(town_all):,} 筆 -> {filename}")

    # ---- Cost（生產成本，已有就跳過） ----
    existing_cost = list(raw_dir.glob(f"cost_{crop}_*.csv"))
    if existing_cost:
        print(f"\n--- 生產成本: 已存在 {existing_cost[0].name}，跳過 ---")
    else:
        print(f"\n--- 生產成本 (cost) ---")
        start_year = datetime.strptime(args.start, "%Y-%m-%d").year
        end_year = datetime.strptime(args.end, "%Y-%m-%d").year
        print(f"  抓取 {start_year} ~ {end_year} 年 ... ", end="", flush=True)
        t0 = time.time()
        cost_df = fetch_cost_data(crop, start_year, end_year)
        elapsed = time.time() - t0
        print(f"{len(cost_df):,} 筆 ({elapsed:.0f}s)")
        if not cost_df.empty:
            filename = f"cost_{crop}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            cost_df.to_csv(raw_dir / filename, index=False, encoding="utf-8-sig")

    # ---- 合併分季檔案 ----
    print(f"\n--- 合併分季檔案 ---")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for source in ["transactions", "tap"]:
        pattern = f"{source}_{crop}_*Q*.csv"
        files = sorted(raw_dir.glob(pattern))
        if not files:
            print(f"  {source}: 無資料")
            continue

        frames = [pd.read_csv(f) for f in files]
        merged = pd.concat(frames, ignore_index=True).drop_duplicates().reset_index(drop=True)
        filename = f"{source}_{crop}_{timestamp}.csv"
        merged.to_csv(raw_dir / filename, index=False, encoding="utf-8-sig")
        print(f"  {source}: {len(merged):,} 筆 -> {filename}")

    # ---- 執行資料處理管線 ----
    print(f"\n--- 資料處理管線 ---")
    from src.data_processor import load_latest_raw_data, process_all, save_processed_data

    raw = load_latest_raw_data(crop)
    api_name = config.CROPS[crop]["transaction_name"]
    result = process_all(raw, crop_name=api_name)
    save_processed_data(result, crop_name=api_name)

    daily = result.get("daily", pd.DataFrame())
    if not daily.empty:
        print(f"  每日時間序列: {len(daily)} 天")
        print(f"  日期範圍: {daily['date'].min()} ~ {daily['date'].max()}")
        print(f"  欄位數: {len(daily.columns)}")

    print(f"\n{'='*60}")
    print("  完成！")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
