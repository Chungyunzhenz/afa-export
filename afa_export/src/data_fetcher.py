"""
=============================================================================
 模組名稱：data_fetcher
 檔案說明：從農業部開放資料 API 抓取農產品相關資料的模組。提供民國／西元日期
           轉換、OData 分頁查詢（$top/$skip）、指數退避重試機制，以及四大
           API 抓取函式（農產品交易行情、鄉鎮作物調查、產銷履歷、生產成本），
           並支援批次抓取與原始資料儲存。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Union

import pandas as pd
import requests

import config

logger = logging.getLogger(__name__)


# ============================================================
# 共用工具
# ============================================================

def _to_western_date(roc_date_str: str) -> str:
    """
    將民國年日期字串轉換為西元日期字串。

    Parameters
    ----------
    roc_date_str : str
        民國年格式字串，例如 "114.01.01"

    Returns
    -------
    str
        西元日期字串，例如 "2025-01-01"
    """
    # 以 "." 分割民國年、月、日
    parts = roc_date_str.strip().split(".")
    # 民國年加 1911 即為西元年
    year = int(parts[0]) + 1911
    return f"{year}-{parts[1]}-{parts[2]}"


def _roc_date_param(dt: Union[datetime, str]) -> str:
    """
    將 datetime 物件或西元日期字串轉為民國年查詢參數格式。

    Parameters
    ----------
    dt : Union[datetime, str]
        datetime 物件或 "YYYY-MM-DD" 格式的西元日期字串

    Returns
    -------
    str
        民國年格式字串，例如 "114.01.01"
    """
    # 若傳入字串，先轉為 datetime
    if isinstance(dt, str):
        dt = datetime.strptime(dt, "%Y-%m-%d")
    # 西元年減 1911 得民國年
    roc_year = dt.year - 1911
    return f"{roc_year}.{dt.month:02d}.{dt.day:02d}"


def _resolve_crop_code(crop_name: str) -> str | None:
    """
    從 config.CROPS 查詢作物代碼，供伺服器端篩選使用。

    Parameters
    ----------
    crop_name : str
        作物通用名稱（如 "甘藍"）或 API 名稱

    Returns
    -------
    str or None
        作物代碼（如 "LA1"），找不到時回傳 None
    """
    # 先以通用名稱直接查詢
    if crop_name in config.CROPS:
        return config.CROPS[crop_name].get("crop_code")
    # 反查：可能傳入的是 API 名稱（如 "甘藍"），需遍歷所有作物比對
    for info in config.CROPS.values():
        if crop_name in (info.get("transaction_name"), info.get("survey_name")):
            return info.get("crop_code")
    return None


def _fetch_paginated(
    url: str,
    params: dict,
    page_size: int = 10000,
    max_retries: int = 3,
) -> list[dict]:
    """
    以 OData 分頁方式取得所有資料。

    使用 $top/$skip 參數迴圈逐頁取得，每次請求間隔
    config.REQUEST_INTERVAL 秒，失敗時交由 _request_with_retry
    以指數退避策略重試。

    Parameters
    ----------
    url : str
        API 端點 URL
    params : dict
        額外查詢參數（不含 $top/$skip）
    page_size : int, optional
        每頁筆數，預設 10000
    max_retries : int, optional
        每頁請求的最大重試次數，預設 3

    Returns
    -------
    list[dict]
        所有分頁合併後的完整記錄清單
    """
    all_records: list[dict] = []
    skip = 0

    while True:
        # 組合分頁參數：$top 控制每頁筆數，$skip 控制偏移量
        page_params = {**params, "$top": page_size, "$skip": skip}

        data = _request_with_retry(url, page_params, max_retries)

        # 若回傳空資料，代表已無更多分頁
        if not data:
            break

        all_records.extend(data)
        logger.info("已取得 %d 筆（累計 %d 筆）", len(data), len(all_records))

        # 若本頁筆數不足 page_size，代表已是最後一頁
        if len(data) < page_size:
            break

        skip += page_size
        # 請求間隔，避免對 API 造成過大壓力
        time.sleep(config.REQUEST_INTERVAL)

    return all_records


def _request_with_retry(
    url: str,
    params: dict,
    max_retries: int = 3,
) -> list[dict]:
    """
    發送 GET 請求並在失敗時以指數退避策略重試。

    Parameters
    ----------
    url : str
        API 端點 URL
    params : dict
        查詢參數
    max_retries : int, optional
        最大重試次數，預設 3

    Returns
    -------
    list[dict]
        JSON 回應（list[dict]），重試耗盡後仍失敗則回傳空 list

    Raises
    ------
    requests.HTTPError
        當 HTTP 狀態碼非 2xx 時拋出（會被內部捕捉並重試）
    """
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, timeout=60, verify=config.VERIFY_SSL)
            resp.raise_for_status()

            data = resp.json()
            if isinstance(data, list):
                return data

            # API 回傳格式不符預期（非 list）
            logger.warning("API 回傳非 list 格式: %s", type(data))
            return []

        except (requests.RequestException, ValueError) as exc:
            # 指數退避：等待 2^attempt 秒（1, 2, 4, ...）
            wait = 2 ** attempt
            logger.warning(
                "請求失敗（第 %d/%d 次）: %s，等待 %ds 後重試",
                attempt + 1, max_retries, exc, wait,
            )
            if attempt < max_retries - 1:
                time.sleep(wait)

    logger.error("重試 %d 次後仍失敗: %s", max_retries, url)
    return []


# ============================================================
# 三支 API Fetcher
# ============================================================

def fetch_farm_transactions(
    crop_name: str,
    start_date: Union[datetime, str],
    end_date: Union[datetime, str],
) -> pd.DataFrame:
    """
    抓取農產品交易行情資料（FarmTransData）。

    向農業部 FarmTransData API 發送查詢，取得指定作物在日期區間內
    的市場交易行情，包含上價、中價、下價、平均價與交易量等欄位。

    Parameters
    ----------
    crop_name : str
        作物通用名稱（如 "甘藍"）或 API 名稱
    start_date : Union[datetime, str]
        起始日期（datetime 物件或 "YYYY-MM-DD" 字串）
    end_date : Union[datetime, str]
        結束日期（datetime 物件或 "YYYY-MM-DD" 字串）

    Returns
    -------
    pd.DataFrame
        包含交易行情的 DataFrame，日期已轉為西元格式，
        數值欄位已轉為 numeric 型別；查無資料時回傳空 DataFrame
    """
    # 解析作物名稱與代碼
    api_name = _resolve_crop_name(crop_name, "transaction_name")
    crop_code = _resolve_crop_code(crop_name)

    # 組合查詢參數（日期需轉為民國年格式）
    params = {
        "StartDate": _roc_date_param(start_date),
        "EndDate": _roc_date_param(end_date),
    }
    if crop_code:
        params["CropCode"] = crop_code

    logger.info(
        "抓取交易行情: %s (%s ~ %s) CropCode=%s",
        api_name, params["StartDate"], params["EndDate"], crop_code,
    )

    records = _fetch_paginated(config.FARM_TRANS_API, params, page_size=10000)

    if not records:
        logger.warning("交易行情查無資料")
        return pd.DataFrame()

    df = pd.DataFrame(records)

    # 前綴匹配篩選作物（API 可能回傳同類別其他品項，需客戶端再過濾）
    if "作物名稱" in df.columns:
        mask = df["作物名稱"].str.contains(api_name, na=False, regex=False)
        df = df[mask].copy()

    # 民國年日期轉西元
    if "交易日期" in df.columns:
        df["交易日期"] = df["交易日期"].apply(_to_western_date)

    # 數值欄位轉型（原始資料為字串格式）
    numeric_cols = ["上價", "中價", "下價", "平均價", "交易量"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df.reset_index(drop=True, inplace=True)
    logger.info("交易行情取得 %d 筆", len(df))
    return df


def fetch_town_crop(
    crop_name: str,
    year: int,
) -> pd.DataFrame:
    """
    抓取鄉鎮作物面積與產量資料（TownCropData）。

    向農業部 TownCropData API 查詢指定作物在某民國年度的
    各鄉鎮種植面積、收穫面積及產量。

    Parameters
    ----------
    crop_name : str
        作物通用名稱（如 "甘藍"）或 API 名稱
    year : int
        民國年（如 112）

    Returns
    -------
    pd.DataFrame
        包含鄉鎮作物資料的 DataFrame，數值欄位已轉為 numeric 型別；
        查無資料時回傳空 DataFrame
    """
    api_name = _resolve_crop_name(crop_name, "survey_name")

    params = {
        "year": year,
        "作物": api_name,
    }

    logger.info("抓取農情調查: %s 年度 %d", api_name, year)

    records = _fetch_paginated(config.TOWN_CROP_API, params)

    if not records:
        logger.warning("農情調查查無資料")
        return pd.DataFrame()

    df = pd.DataFrame(records)

    # 前綴匹配篩選作物（API 伺服器端篩選可能未完全生效，需客戶端再過濾）
    if "作物" in df.columns:
        mask = df["作物"].str.contains(api_name, na=False, regex=False)
        df = df[mask].copy()

    # 數值欄位轉型
    numeric_cols = ["種植面積(公頃)", "收穫面積(公頃)", "每公頃收穫量(公斤)", "收量(公斤)"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    logger.info("農情調查取得 %d 筆", len(df))
    return df


def fetch_tap_data(
    crop_name: str,
    start_date: Union[datetime, str],
    end_date: Union[datetime, str],
) -> pd.DataFrame:
    """
    抓取產銷履歷交易資料（TAPData）。

    向農業部 TAPData API 查詢具產銷履歷認證的農產品交易記錄，
    包含交易金額與交易量。注意此 API 使用西元日期，無需民國年轉換。

    Parameters
    ----------
    crop_name : str
        作物通用名稱（如 "甘藍"）或 API 名稱
    start_date : Union[datetime, str]
        起始日期（datetime 物件或 "YYYY-MM-DD" 字串）
    end_date : Union[datetime, str]
        結束日期（datetime 物件或 "YYYY-MM-DD" 字串）

    Returns
    -------
    pd.DataFrame
        包含產銷履歷的 DataFrame（日期為西元格式），數值欄位已轉型；
        查無資料時回傳空 DataFrame
    """
    api_name = _resolve_crop_name(crop_name, "transaction_name")
    crop_code = _resolve_crop_code(crop_name)

    # TAPData 使用西元日期（與 FarmTransData 不同）
    if isinstance(start_date, datetime):
        start_str = start_date.strftime("%Y-%m-%d")
    else:
        start_str = start_date

    if isinstance(end_date, datetime):
        end_str = end_date.strftime("%Y-%m-%d")
    else:
        end_str = end_date

    params = {
        "StartDate": start_str,
        "EndDate": end_str,
    }
    if crop_code:
        params["CropCode"] = crop_code

    logger.info("抓取產銷履歷: %s (%s ~ %s) CropCode=%s", api_name, start_str, end_str, crop_code)

    records = _fetch_paginated(config.TAP_DATA_API, params, page_size=10000)

    if not records:
        logger.warning("產銷履歷查無資料")
        return pd.DataFrame()

    df = pd.DataFrame(records)

    # 前綴匹配篩選作物（跳過 NaN 值）
    if "作物名稱" in df.columns:
        mask = df["作物名稱"].str.contains(api_name, na=False, regex=False)
        df = df[mask].copy()

    # 數值欄位轉型
    numeric_cols = ["交易金額_元", "交易量_公斤"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df.reset_index(drop=True, inplace=True)
    logger.info("產銷履歷取得 %d 筆", len(df))
    return df


def fetch_cost_data(
    crop_name: str,
    start_year: int = 2015,
    end_year: int = 2024,
) -> pd.DataFrame:
    """
    抓取農產品生產成本調查資料。

    按年度逐年向 API 抓取資料，由於伺服器端 PRODUCTNAME 篩選參數無效，
    因此改以客戶端比對作物名稱進行篩選。

    Parameters
    ----------
    crop_name : str
        作物通用名稱（如 "甘藍"）
    start_year : int, optional
        起始西元年，預設 2015
    end_year : int, optional
        結束西元年，預設 2024

    Returns
    -------
    pd.DataFrame
        包含生產成本的 DataFrame，主要欄位：YEAR, COSTITEM, PRICE, COUNTYNAME；
        查無資料時回傳空 DataFrame
    """
    cost_name = _resolve_crop_name(crop_name, "cost_name")

    logger.info("抓取生產成本: %s (%d ~ %d)", cost_name, start_year, end_year)

    all_records: list[dict] = []
    for year in range(start_year, end_year + 1):
        params = {
            "UnitId": config.COST_DATA_UNIT_ID,
            "YEAR": str(year),
        }
        records = _fetch_paginated(config.COST_DATA_API, params, page_size=10000)
        # 客戶端篩選：比對作物名稱是否包含目標名稱
        filtered = [r for r in records if cost_name in r.get("PRODUCTNAME", "")]
        all_records.extend(filtered)
        logger.info("成本 %d: %d/%d 筆（篩選後/全部）", year, len(filtered), len(records))
        time.sleep(config.REQUEST_INTERVAL)

    if not all_records:
        logger.warning("生產成本查無資料")
        return pd.DataFrame()

    df = pd.DataFrame(all_records)

    # 清理欄位：去除前後空白
    if "COSTITEM" in df.columns:
        df["COSTITEM"] = df["COSTITEM"].str.strip()
    if "COUNTYNAME" in df.columns:
        df["COUNTYNAME"] = df["COUNTYNAME"].str.strip()
    if "PRICE" in df.columns:
        df["PRICE"] = pd.to_numeric(df["PRICE"], errors="coerce")

    df.reset_index(drop=True, inplace=True)
    logger.info("生產成本取得 %d 筆", len(df))
    return df


# ============================================================
# 高階整合
# ============================================================

def fetch_all_data(
    crop_common_name: str,
    start_date: Union[datetime, str],
    end_date: Union[datetime, str],
) -> dict[str, pd.DataFrame]:
    """
    一次取得四個來源的資料：交易行情、農情調查、產銷履歷、生產成本。

    此函式作為批次抓取的高階入口，依序呼叫各 API fetcher，
    並將農情調查依涵蓋的民國年範圍逐年抓取後合併。

    Parameters
    ----------
    crop_common_name : str
        作物通用名稱（如 "甘藍"）
    start_date : Union[datetime, str]
        起始日期（datetime 物件或 "YYYY-MM-DD" 字串）
    end_date : Union[datetime, str]
        結束日期（datetime 物件或 "YYYY-MM-DD" 字串）

    Returns
    -------
    dict[str, pd.DataFrame]
        包含四個來源的字典：
        {"transactions": df, "town_crop": df, "tap": df, "cost": df}
    """
    # 將日期統一轉為 datetime，以便計算民國年範圍
    if isinstance(start_date, str):
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    else:
        start_dt = start_date

    if isinstance(end_date, str):
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    else:
        end_dt = end_date

    # 計算民國年範圍（供農情調查 API 使用）
    roc_start_year = start_dt.year - 1911
    roc_end_year = end_dt.year - 1911

    # 交易行情
    transactions = fetch_farm_transactions(crop_common_name, start_date, end_date)

    # 農情調查（逐年抓取涵蓋的所有年份）
    town_crop_frames = []
    for roc_year in range(roc_start_year, roc_end_year + 1):
        df = fetch_town_crop(crop_common_name, roc_year)
        if not df.empty:
            town_crop_frames.append(df)

    town_crop = pd.concat(town_crop_frames, ignore_index=True) if town_crop_frames else pd.DataFrame()

    # 產銷履歷
    tap = fetch_tap_data(crop_common_name, start_date, end_date)

    # 生產成本
    cost = fetch_cost_data(crop_common_name, start_dt.year, end_dt.year)

    return {
        "transactions": transactions,
        "town_crop": town_crop,
        "tap": tap,
        "cost": cost,
    }


def save_raw_data(data: dict[str, pd.DataFrame], crop_name: str) -> None:
    """
    將原始資料存入 data/raw/<crop_name>/ 目錄。

    每個資料來源各存一個 CSV 檔，檔名格式為
    {source}_{crop}_{timestamp}.csv，方便追蹤抓取時間。

    Parameters
    ----------
    data : dict[str, pd.DataFrame]
        fetch_all_data 回傳的字典
    crop_name : str
        作物名稱（用於目錄路徑與檔名）
    """
    out_dir = config.raw_dir_for(crop_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for source_name, df in data.items():
        # 跳過空的 DataFrame，不產生空檔案
        if df.empty:
            logger.info("跳過空資料: %s", source_name)
            continue

        filename = f"{source_name}_{crop_name}_{timestamp}.csv"
        filepath = out_dir / filename
        # 以 utf-8-sig 編碼儲存，確保 Excel 可正確顯示中文
        df.to_csv(filepath, index=False, encoding="utf-8-sig")
        logger.info("已儲存: %s（%d 筆）", filepath, len(df))


# ============================================================
# 內部輔助
# ============================================================

def _resolve_crop_name(crop_name: str, name_type: str) -> str:
    """
    將通用名稱解析為 API 端使用的作物名稱。

    若 crop_name 存在於 config.CROPS 對照表中，回傳對應的 API 名稱；
    否則直接回傳原名稱（假設使用者已傳入正確的 API 名稱）。

    Parameters
    ----------
    crop_name : str
        通用名稱或 API 名稱
    name_type : str
        欲取得的名稱類型，例如 "transaction_name"、"survey_name" 或 "cost_name"

    Returns
    -------
    str
        API 端使用的作物名稱
    """
    if crop_name in config.CROPS:
        return config.CROPS[crop_name][name_type]
    return crop_name
