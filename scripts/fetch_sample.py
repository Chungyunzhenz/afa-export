"""
=============================================================================
 模組名稱：fetch_sample
 檔案說明：抓取甘藍近期樣本資料（約 2–3 週），用於驗證三支 API
           （FarmTransData、TownCropData、TAPData）的回傳結構與內容正確性。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

import logging
import sys
import urllib3
from pathlib import Path

# 抑制 SSL 驗證關閉的警告（data.moa.gov.tw 憑證問題）
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# 將專案根目錄加入 sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data_fetcher import (
    fetch_farm_transactions,
    fetch_tap_data,
    fetch_town_crop,
    save_raw_data,
)

# 設定 logging — 顯示抓取過程
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """
    主程式：依序抓取交易行情、農情調查、產銷履歷三類資料，
    驗證 API 結構後儲存至 data/raw/。
    """
    crop = "甘藍"
    start_date = "2026-02-24"
    end_date = "2026-03-03"
    roc_year = 113  # 民國 113 年（2024）

    results: dict = {}

    # --- 1. FarmTransData（交易行情）---
    logger.info("=" * 60)
    logger.info("1) 抓取交易行情（FarmTransData）")
    logger.info("=" * 60)
    df_trans = fetch_farm_transactions(crop, start_date, end_date)
    results["transactions"] = df_trans
    logger.info("交易行情 shape: %s", df_trans.shape)
    if not df_trans.empty:
        print("\n>>> 交易行情前 5 筆：")
        print(df_trans.head().to_string())
        print(f"\n欄位：{list(df_trans.columns)}")
    else:
        print("\n>>> 交易行情：無資料")

    # --- 2. TownCropData（鄉鎮面積產量）---
    logger.info("=" * 60)
    logger.info("2) 抓取農情調查（TownCropData）— 民國 %d 年", roc_year)
    logger.info("=" * 60)
    df_town = fetch_town_crop(crop, roc_year)
    results["town_crop"] = df_town
    logger.info("農情調查 shape: %s", df_town.shape)
    if not df_town.empty:
        print("\n>>> 農情調查前 5 筆：")
        print(df_town.head().to_string())
        print(f"\n欄位：{list(df_town.columns)}")
    else:
        print("\n>>> 農情調查：無資料")

    # --- 3. TAPData（產銷履歷）---
    logger.info("=" * 60)
    logger.info("3) 抓取產銷履歷（TAPData）")
    logger.info("=" * 60)
    df_tap = fetch_tap_data(crop, start_date, end_date)
    results["tap"] = df_tap
    logger.info("產銷履歷 shape: %s", df_tap.shape)
    if not df_tap.empty:
        print("\n>>> 產銷履歷前 5 筆：")
        print(df_tap.head().to_string())
        print(f"\n欄位：{list(df_tap.columns)}")
    else:
        print("\n>>> 產銷履歷：無資料")

    # --- 儲存原始資料 ---
    logger.info("=" * 60)
    logger.info("儲存原始資料至 data/raw/")
    logger.info("=" * 60)
    save_raw_data(results, "甘藍")

    # --- 總結 ---
    print("\n" + "=" * 60)
    print("抓取完成摘要：")
    for name, df in results.items():
        print(f"  {name:20s} → {df.shape[0]:>5d} 筆, {df.shape[1]:>3d} 欄")
    print("=" * 60)


if __name__ == "__main__":
    main()
