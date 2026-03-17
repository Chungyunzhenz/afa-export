"""
=============================================================================
 模組名稱：fetch_historical
 檔案說明：批次抓取歷史農產交易資料（2015–2026），以季度為單位分批抓取，
           支援中斷續傳、去重合併、--clean 清除舊檔、--quarters 限制季度數等參數。
           抓取完成後自動執行合併與資料處理管線。

 專案：台灣農糧產銷情勢預測系統
=============================================================================

Usage:
    # 完整執行（有 CropCode 約 1 小時；無 CropCode 如文心蘭需 12+ 小時）
    py scripts/fetch_historical.py

    # 清除舊的不完整 chunk 後重新抓取
    py scripts/fetch_historical.py --clean

    # 只抓前 N 季（測試用）
    py scripts/fetch_historical.py --quarters 1

    # 指定作物
    py scripts/fetch_historical.py --crop 甘藍

    # 跳過最後的合併與處理管線
    py scripts/fetch_historical.py --no-merge
"""

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

# 確保 project root 在 sys.path 中
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data_fetcher import fetch_farm_transactions, fetch_tap_data, fetch_town_crop, fetch_cost_data

logger = logging.getLogger(__name__)


# ============================================================
# 季度區間產生
# ============================================================

def generate_quarters(start: str, end: str) -> list[tuple[str, str, str]]:
    """
    根據起迄日期動態產生所有季度區間，並裁剪首尾至實際範圍。

    Parameters
    ----------
    start : str
        起始日期，格式 "YYYY-MM-DD"
    end : str
        結束日期，格式 "YYYY-MM-DD"

    Returns
    -------
    list[tuple[str, str, str]]
        每個元素為 (label, start_date, end_date)，
        例如 [("2023Q2", "2023-04-01", "2023-06-30")]
    """
    # 每季標準邊界：(季度編號, 起始月, 結束月, 結束日)
    Q_BOUNDS = [
        (1, 1, 3, 31),   # Q1: 01/01 - 03/31
        (2, 4, 6, 30),   # Q2: 04/01 - 06/30
        (3, 7, 9, 30),   # Q3: 07/01 - 09/30
        (4, 10, 12, 31), # Q4: 10/01 - 12/31
    ]

    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")

    result = []
    for year in range(start_dt.year, end_dt.year + 1):
        for q_num, s_month, e_month, e_day in Q_BOUNDS:
            qs = datetime(year, s_month, 1)
            qe = datetime(year, e_month, e_day)
            # 跳過不在範圍內的季度
            if qe < start_dt or qs > end_dt:
                continue
            actual_start = max(qs, start_dt).strftime("%Y-%m-%d")
            actual_end = min(qe, end_dt).strftime("%Y-%m-%d")
            label = f"{year}Q{q_num}"
            result.append((label, actual_start, actual_end))

    return result


# ============================================================
# Checkpoint — 掃描已完成的分季檔案
# ============================================================

def _chunk_filename(source: str, crop: str, label: str) -> str:
    """
    產生分季檔案名稱。

    Parameters
    ----------
    source : str
        資料來源（"transactions" 或 "tap"）
    crop : str
        作物名稱
    label : str
        季度標籤（如 "2023Q2"）

    Returns
    -------
    str
        檔案名稱
    """
    return f"{source}_{crop}_{label}.csv"


def get_completed_quarters(
    raw_dir: Path,
    source: str,
    crop: str,
) -> set[str]:
    """
    掃描已完成的分季檔案，回傳已完成的季度標籤集合，用於續傳判斷。

    Parameters
    ----------
    raw_dir : Path
        data/raw/ 目錄路徑
    source : str
        資料來源（"transactions" 或 "tap"）
    crop : str
        作物名稱（如 "甘藍"）

    Returns
    -------
    set[str]
        已完成的季度 label 集合，如 {"2023Q2", "2023Q3"}
    """
    completed = set()
    pattern = f"{source}_{crop}_*Q*.csv"
    for filepath in raw_dir.glob(pattern):
        # 從檔名提取 label: transactions_甘藍_2023Q2.csv -> 2023Q2
        stem = filepath.stem
        parts = stem.split("_")
        if len(parts) >= 3:
            label = parts[-1]
            completed.add(label)
    return completed


# ============================================================
# 單季抓取
# ============================================================

def fetch_quarter(
    source: str,
    crop: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    """
    抓取單一季度的資料，依 source 決定呼叫哪支 API。

    Parameters
    ----------
    source : str
        資料來源（"transactions" 或 "tap"）
    crop : str
        作物通用名稱（如 "甘藍"）
    start : str
        起始日期 "YYYY-MM-DD"
    end : str
        結束日期 "YYYY-MM-DD"

    Returns
    -------
    pd.DataFrame
        抓取到的資料
    """
    if source == "transactions":
        return fetch_farm_transactions(crop, start, end)
    elif source == "tap":
        return fetch_tap_data(crop, start, end)
    else:
        raise ValueError(f"未知的資料來源: {source}")


# ============================================================
# 合併分季檔案
# ============================================================

def merge_chunks(
    raw_dir: Path,
    source: str,
    crop: str,
) -> pd.DataFrame:
    """
    合併所有分季檔案，去除重複列後回傳。

    Parameters
    ----------
    raw_dir : Path
        data/raw/ 目錄路徑
    source : str
        資料來源（"transactions" 或 "tap"）
    crop : str
        作物名稱

    Returns
    -------
    pd.DataFrame
        合併去重後的 DataFrame
    """
    pattern = f"{source}_{crop}_*Q*.csv"
    files = sorted(raw_dir.glob(pattern))

    if not files:
        logger.warning("找不到 %s 的分季檔案", source)
        return pd.DataFrame()

    frames = []
    for f in files:
        df = pd.read_csv(f)
        frames.append(df)
        logger.info("讀取 %s（%d 筆）", f.name, len(df))

    merged = pd.concat(frames, ignore_index=True)
    before = len(merged)
    merged = merged.drop_duplicates()
    merged = merged.reset_index(drop=True)
    after = len(merged)

    if before != after:
        logger.info("%s 去重: %d -> %d 筆（移除 %d 筆）", source, before, after, before - after)

    return merged


# ============================================================
# 主流程
# ============================================================

def main() -> None:
    """主流程：解析命令列參數 → 分季抓取 → 合併 → 執行資料處理管線。"""
    parser = argparse.ArgumentParser(description="抓取歷史資料（分季，支援中斷續傳）")
    parser.add_argument("--crop", default="甘藍", help="作物名稱（預設: 甘藍）")
    parser.add_argument("--start", default="2015-01-01", help="起始日期（預設: 2015-01-01）")
    parser.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"),
                        help="結束日期（預設: 今天）")
    parser.add_argument("--quarters", type=int, default=0, help="只抓前 N 季（0=全部）")
    parser.add_argument("--no-merge", action="store_true", help="跳過合併與處理管線")
    parser.add_argument("--clean", action="store_true", help="刪除舊的不完整 chunk 後重新抓取")
    args = parser.parse_args()

    # 設定 logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    crop = args.crop
    raw_dir = config.raw_dir_for(crop)
    raw_dir.mkdir(parents=True, exist_ok=True)
    quarters = generate_quarters(args.start, args.end)

    # 若指定 --quarters 則只取前 N 季
    if args.quarters > 0:
        quarters = quarters[:args.quarters]

    total = len(quarters)
    print(f"\n{'='*60}")
    print(f"  歷史資料抓取: {crop}")
    print(f"  範圍: {args.start} ~ {args.end}")
    print(f"  季度數: {total}")
    print(f"{'='*60}\n")

    # ---- --clean: 刪除舊的分季 chunk ----
    if args.clean:
        for source in ["transactions", "tap"]:
            old_files = list(raw_dir.glob(f"{source}_{crop}_*Q*.csv"))
            if old_files:
                print(f"  清除 {source} 舊 chunk: {len(old_files)} 個檔案")
                for f in old_files:
                    f.unlink()
            else:
                print(f"  {source}: 無舊 chunk 需清除")

    # ---- 分季抓取 transactions 和 tap ----
    for source in ["transactions", "tap"]:
        completed = get_completed_quarters(raw_dir, source, crop)
        source_label = "交易行情" if source == "transactions" else "產銷履歷"

        print(f"\n--- {source_label} ({source}) ---")

        for i, (label, q_start, q_end) in enumerate(quarters, 1):
            # 已存在的季度跳過（續傳機制）
            if label in completed:
                print(f"  [{i:2d}/{total}] {label} {q_start} ~ {q_end} ... 已存在，跳過")
                continue

            print(f"  [{i:2d}/{total}] 抓取 {source_label} {q_start} ~ {q_end} ... ", end="", flush=True)
            t0 = time.time()

            df = fetch_quarter(source, crop, q_start, q_end)

            elapsed = time.time() - t0

            if df.empty:
                print(f"0 筆 ({elapsed:.0f}s)")
            else:
                # 儲存分季檔案作為 checkpoint
                filename = _chunk_filename(source, crop, label)
                filepath = raw_dir / filename
                df.to_csv(filepath, index=False, encoding="utf-8-sig")
                print(f"{len(df):,} 筆 ({elapsed:.0f}s)")

    # ---- TownCropData（農情調查，按年抓取） ----
    print(f"\n--- 農情調查 (town_crop) ---")

    start_year = datetime.strptime(args.start, "%Y-%m-%d").year
    end_year = datetime.strptime(args.end, "%Y-%m-%d").year
    roc_years = range(start_year - 1911, end_year - 1911 + 1)

    town_crop_frames = []
    for roc_year in roc_years:
        western_year = roc_year + 1911
        print(f"  抓取民國 {roc_year} 年（西元 {western_year}）... ", end="", flush=True)
        t0 = time.time()

        df = fetch_town_crop(crop, roc_year)

        elapsed = time.time() - t0
        print(f"{len(df):,} 筆 ({elapsed:.0f}s)")

        if not df.empty:
            town_crop_frames.append(df)

    if town_crop_frames:
        town_crop_all = pd.concat(town_crop_frames, ignore_index=True)
        town_crop_all = town_crop_all.drop_duplicates().reset_index(drop=True)
        filename = f"town_crop_{crop}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        filepath = raw_dir / filename
        town_crop_all.to_csv(filepath, index=False, encoding="utf-8-sig")
        print(f"  農情調查合計: {len(town_crop_all):,} 筆 -> {filepath.name}")

    # ---- CostData（生產成本，按年抓取） ----
    print(f"\n--- 生產成本 (cost) ---")
    print(f"  抓取 {start_year} ~ {end_year} 年 ... ", end="", flush=True)
    t0 = time.time()
    cost_df = fetch_cost_data(crop, start_year, end_year)
    elapsed = time.time() - t0
    print(f"{len(cost_df):,} 筆 ({elapsed:.0f}s)")

    if not cost_df.empty:
        filename = f"cost_{crop}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        filepath = raw_dir / filename
        cost_df.to_csv(filepath, index=False, encoding="utf-8-sig")
        print(f"  已儲存: {filepath.name}")

    # ---- 合併分季檔案 ----
    if args.no_merge:
        print("\n已跳過合併步驟 (--no-merge)")
        return

    print(f"\n--- 合併分季檔案 ---")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for source in ["transactions", "tap"]:
        merged = merge_chunks(raw_dir, source, crop)
        if merged.empty:
            print(f"  {source}: 無資料")
            continue

        filename = f"{source}_{crop}_{timestamp}.csv"
        filepath = raw_dir / filename
        merged.to_csv(filepath, index=False, encoding="utf-8-sig")
        print(f"  {source}: {len(merged):,} 筆 -> {filepath.name}")

    # ---- 執行資料處理管線 ----
    print(f"\n--- 資料處理管線 ---")
    from src.data_processor import load_latest_raw_data, process_all, save_processed_data

    raw = load_latest_raw_data(crop)
    api_name = config.CROPS[crop]["transaction_name"] if crop in config.CROPS else crop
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
