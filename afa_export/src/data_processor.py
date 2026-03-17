"""
=============================================================================
 模組名稱：data_processor
 檔案說明：資料清洗與特徵工程模組。負責日期正規化、每日聚合（加權平均價格與
           交易量）、鄉鎮作物資料處理、生產成本處理、多來源時間序列合併、
           特徵工程（滯後值、滾動統計、季節性、價格變化率）、預警指標計算、
           Prophet 與 XGBoost 資料集準備，以及完整處理管線的串接。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


# ============================================================
# 第一組：日期標準化
# ============================================================

def normalize_transaction_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    將交易行情的日期欄位轉為 datetime64 型別。

    將 data_fetcher 已轉為 "YYYY-MM-DD" 字串的交易日期進一步轉為
    pandas datetime64，並移除無法解析的不合法日期列。

    Parameters
    ----------
    df : pd.DataFrame
        含 '交易日期' 欄位的 DataFrame（格式為 "YYYY-MM-DD" 字串）

    Returns
    -------
    pd.DataFrame
        日期已轉為 datetime64 的 DataFrame，不合法日期列已被移除
    """
    if df.empty or "交易日期" not in df.columns:
        return df.copy()

    result = df.copy()
    result["交易日期"] = pd.to_datetime(result["交易日期"], format="%Y-%m-%d", errors="coerce")
    before = len(result)
    result = result.dropna(subset=["交易日期"]).reset_index(drop=True)
    dropped = before - len(result)
    if dropped:
        logger.warning("移除 %d 筆不合法交易日期", dropped)
    return result


def normalize_tap_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    將產銷履歷的日期欄位轉為 datetime64 型別。

    產銷履歷 API 回傳的日期格式為 "YYYYMMDD"（無分隔符號），
    需以對應格式解析。

    Parameters
    ----------
    df : pd.DataFrame
        含 '交易日期' 欄位的 DataFrame（格式為 "YYYYMMDD" 字串）

    Returns
    -------
    pd.DataFrame
        日期已轉為 datetime64 的 DataFrame，不合法日期列已被移除
    """
    if df.empty or "交易日期" not in df.columns:
        return df.copy()

    result = df.copy()
    result["交易日期"] = pd.to_datetime(result["交易日期"], format="%Y%m%d", errors="coerce")
    before = len(result)
    result = result.dropna(subset=["交易日期"]).reset_index(drop=True)
    dropped = before - len(result)
    if dropped:
        logger.warning("移除 %d 筆不合法 TAP 交易日期", dropped)
    return result


# ============================================================
# 第二組：每日聚合
# ============================================================

def aggregate_daily_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    將交易行情聚合為每日一筆（全國加權平均）。

    以交易量為權重，跨市場、跨品種進行聚合。交易量為 NaN 或 0 的列
    會先被排除，以避免影響加權計算。

    Parameters
    ----------
    df : pd.DataFrame
        已轉日期的交易行情 DataFrame，需含 '交易日期'、'平均價'、
        '交易量'、'上價'、'中價'、'下價'、'市場名稱'、'作物名稱' 等欄位

    Returns
    -------
    pd.DataFrame
        每日聚合 DataFrame，欄位包含：
        date, avg_price, total_volume, high_price, mid_price,
        low_price, market_count, variety_count
    """
    if df.empty:
        return pd.DataFrame(columns=[
            "date", "avg_price", "total_volume", "high_price",
            "mid_price", "low_price", "market_count", "variety_count",
        ])

    result = df.copy()

    # 排除交易量為 NaN 或 0 的列，避免加權平均計算錯誤
    result = result[result["交易量"].notna() & (result["交易量"] > 0)].copy()

    if result.empty:
        return pd.DataFrame(columns=[
            "date", "avg_price", "total_volume", "high_price",
            "mid_price", "low_price", "market_count", "variety_count",
        ])

    def _agg(group: pd.DataFrame) -> pd.Series:
        """單日聚合：以交易量加權計算平均價與中價。"""
        vol = group["交易量"]
        total_vol = vol.sum()
        return pd.Series({
            "avg_price": (group["平均價"] * vol).sum() / total_vol,
            "total_volume": total_vol,
            "high_price": group["上價"].max(),
            "mid_price": (group["中價"] * vol).sum() / total_vol,
            "low_price": group["下價"].min(),
            "market_count": group["市場名稱"].nunique(),
            "variety_count": group["作物名稱"].nunique(),
        })

    # 依交易日期分組聚合
    daily = result.groupby("交易日期").apply(_agg, include_groups=False).reset_index()
    daily = daily.rename(columns={"交易日期": "date"})
    logger.info("交易行情聚合為 %d 個交易日", len(daily))
    return daily


def aggregate_daily_tap(df: pd.DataFrame) -> pd.DataFrame:
    """
    將產銷履歷聚合為每日一筆。

    計算每日的總交易量、總交易金額、平均單價及記錄筆數。

    Parameters
    ----------
    df : pd.DataFrame
        已轉日期的產銷履歷 DataFrame，需含 '交易日期'、'交易量_公斤'、
        '交易金額_元' 等欄位

    Returns
    -------
    pd.DataFrame
        每日聚合 DataFrame，欄位包含：
        date, tap_volume, tap_amount, tap_avg_price, tap_record_count
    """
    if df.empty:
        return pd.DataFrame(columns=[
            "date", "tap_volume", "tap_amount",
            "tap_avg_price", "tap_record_count",
        ])

    daily = df.groupby("交易日期").agg(
        tap_volume=("交易量_公斤", "sum"),
        tap_amount=("交易金額_元", "sum"),
        tap_record_count=("交易量_公斤", "count"),
    ).reset_index()

    # 計算每日加權平均單價（避免除以零）
    daily["tap_avg_price"] = daily["tap_amount"] / daily["tap_volume"].replace(0, np.nan)
    daily = daily.rename(columns={"交易日期": "date"})
    # 調整欄位順序以保持一致性
    daily = daily[["date", "tap_volume", "tap_amount", "tap_avg_price", "tap_record_count"]]
    logger.info("產銷履歷聚合為 %d 個交易日", len(daily))
    return daily


# ============================================================
# 第三組：TownCropData 處理
# ============================================================

def process_town_crop(
    df: pd.DataFrame,
    crop_name: str = "甘藍",
) -> pd.DataFrame:
    """
    處理鄉鎮作物面積與產量資料，產出年度全國聚合結果。

    以作物名稱前綴匹配篩選目標作物，僅取「全年」期作以避免
    重複計算，再按年度加總為全國數據。

    Parameters
    ----------
    df : pd.DataFrame
        原始 TownCropData DataFrame，需含 '作物'、'期作'、'年度'、
        '種植面積(公頃)'、'收穫面積(公頃)'、'收量(公斤)' 等欄位
    crop_name : str, optional
        作物名稱前綴，預設 "甘藍"

    Returns
    -------
    pd.DataFrame
        年度聚合 DataFrame，欄位包含：
        year, total_planted_area, total_harvest_area,
        total_production, avg_yield_per_hectare
    """
    if df.empty:
        return pd.DataFrame(columns=[
            "year", "total_planted_area", "total_harvest_area",
            "total_production", "avg_yield_per_hectare",
        ])

    result = df.copy()

    # 前綴匹配篩選作物（例如 "甘藍" 會匹配 "甘藍-初秋"、"甘藍-改良種" 等）
    if "作物" in result.columns:
        mask = result["作物"].str.contains(crop_name, na=False, regex=False)
        result = result[mask].copy()

    # 只取「全年」期作，避免與各期作重複計算
    if "期作" in result.columns:
        result = result[result["期作"] == "全年"].copy()

    if result.empty:
        return pd.DataFrame(columns=[
            "year", "total_planted_area", "total_harvest_area",
            "total_production", "avg_yield_per_hectare",
        ])

    # 民國年轉西元年
    result["year"] = result["年度"].astype(int) + 1911

    # 按年度加總全國種植面積、收穫面積、總產量
    annual = result.groupby("year").agg(
        total_planted_area=("種植面積(公頃)", "sum"),
        total_harvest_area=("收穫面積(公頃)", "sum"),
        total_production=("收量(公斤)", "sum"),
    ).reset_index()

    # 計算平均單位面積產量（公斤/公頃）
    annual["avg_yield_per_hectare"] = (
        annual["total_production"] / annual["total_harvest_area"].replace(0, np.nan)
    )

    logger.info("農情調查處理完成: %d 個年度", len(annual))
    return annual


# ============================================================
# 第三組之二：生產成本處理
# ============================================================

def process_cost_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    處理生產成本調查資料，產出年度成本摘要。

    從明細的成本項目中萃取關鍵指標（種苗費、肥料費、農藥費、
    人工費、機械費等），並計算每公斤生產成本與損益。

    Parameters
    ----------
    df : pd.DataFrame
        原始 CostData DataFrame，需含 YEAR, COSTITEM, PRICE,
        COUNTYNAME, PRODUCTNAME 等欄位

    Returns
    -------
    pd.DataFrame
        年度成本摘要 DataFrame，欄位包含：
        year, cost_total, cost_seed, cost_fertilizer, cost_pesticide,
        cost_labor, cost_machine, cost_per_kg, avg_production,
        gross_revenue, profit
    """
    if df.empty:
        return pd.DataFrame(columns=[
            "year", "cost_total", "cost_seed", "cost_fertilizer",
            "cost_pesticide", "cost_labor", "cost_machine",
            "cost_per_kg", "avg_production", "gross_revenue", "profit",
        ])

    result = df.copy()

    # 只取全國平均（COUNTYNAME 為 NaN 或空字串代表全國層級的記錄）
    national = result[result["COUNTYNAME"].isna() | (result["COUNTYNAME"] == "")].copy()
    if national.empty:
        # 若無全國記錄，退而求其次取所有縣市的平均
        national = result.copy()

    # 關鍵成本項目對照表（涵蓋歷年名稱差異，確保跨年度相容）
    item_map = {
        "生產成本總計": "cost_total",
        "生產費用總計": "cost_total",         # 2015-2017 舊名稱
        "第二種生產成本": "cost_total",        # 部分年度使用此名稱
        "第二種生產費": "cost_total",          # 2015-2017 舊名稱
        "種　苗　費": "cost_seed",
        "肥　料　費": "cost_fertilizer",
        "農　藥　費": "cost_pesticide",
        "人　工　費": "cost_labor",
        "機械/包工費": "cost_machine",
        "人機工費": "cost_machine",            # 2015-2017 舊名稱
        "包　工　費": "cost_machine",          # 備用比對
        "樣本平均產量": "avg_production",
        "主產物價值": "gross_revenue",
        "損　　　益": "profit",
    }

    rows = []
    for year, grp in national.groupby("YEAR"):
        row = {"year": int(year)}
        for _, r in grp.iterrows():
            cost_item = r["COSTITEM"].strip()
            # 移除編號後綴（如 "生產成本總計　（19）" -> "生產成本總計"）
            clean_item = cost_item.split("（")[0].split("(")[0].strip()
            # 逐一比對成本項目對照表
            for prefix, col_name in item_map.items():
                if clean_item.startswith(prefix):
                    # 不覆蓋已設定的值（優先保留先匹配到的項目）
                    if col_name not in row:
                        row[col_name] = r["PRICE"]
                    break
        rows.append(row)

    annual_cost = pd.DataFrame(rows)

    # 計算每公斤生產成本 = 生產成本總計 / 樣本平均產量
    if "cost_total" in annual_cost.columns and "avg_production" in annual_cost.columns:
        annual_cost["cost_per_kg"] = (
            annual_cost["cost_total"] / annual_cost["avg_production"].replace(0, np.nan)
        )

    # 確保所有預期欄位都存在（缺少的填 NaN）
    for col in item_map.values():
        if col not in annual_cost.columns:
            annual_cost[col] = np.nan
    if "cost_per_kg" not in annual_cost.columns:
        annual_cost["cost_per_kg"] = np.nan

    annual_cost = annual_cost.sort_values("year").reset_index(drop=True)
    logger.info("生產成本處理完成: %d 個年度", len(annual_cost))
    return annual_cost


# ============================================================
# 第四組：合併為每日時間序列
# ============================================================

def build_daily_time_series(
    trans_daily: pd.DataFrame,
    tap_daily: pd.DataFrame,
    town_crop_annual: pd.DataFrame,
    cost_annual: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    合併多來源為完整每日時間序列。

    建立連續日期範圍，以 left join 依序合併交易行情、產銷履歷、
    農情調查及生產成本資料。年度資料以 year 欄位 broadcast 為
    每日常數。非交易日的價格以前值填補（forward fill），
    交易量與計數則填 0。

    Parameters
    ----------
    trans_daily : pd.DataFrame
        aggregate_daily_transactions 的輸出
    tap_daily : pd.DataFrame
        aggregate_daily_tap 的輸出
    town_crop_annual : pd.DataFrame
        process_town_crop 的輸出
    cost_annual : pd.DataFrame or None, optional
        process_cost_data 的輸出，可為 None

    Returns
    -------
    pd.DataFrame
        合併後的完整每日時間序列 DataFrame，含 is_trading_day 標記
    """
    # 蒐集所有來源的日期，用以決定時間範圍
    all_dates = []
    if not trans_daily.empty:
        all_dates.extend(trans_daily["date"].tolist())
    if not tap_daily.empty:
        all_dates.extend(tap_daily["date"].tolist())

    if not all_dates:
        logger.warning("無交易資料，無法建立時間序列")
        return pd.DataFrame()

    min_date = pd.Timestamp(min(all_dates))
    max_date = pd.Timestamp(max(all_dates))

    # 建立從最早到最晚的連續日期範圍
    date_range = pd.date_range(start=min_date, end=max_date, freq="D")
    daily = pd.DataFrame({"date": date_range})

    # Left join 交易行情（每日加權平均價格與交易量）
    if not trans_daily.empty:
        trans_daily = trans_daily.copy()
        trans_daily["date"] = pd.to_datetime(trans_daily["date"])
        daily = daily.merge(trans_daily, on="date", how="left")

    # Left join 產銷履歷
    if not tap_daily.empty:
        tap_daily = tap_daily.copy()
        tap_daily["date"] = pd.to_datetime(tap_daily["date"])
        daily = daily.merge(tap_daily, on="date", how="left")

    # Left join 農情調查（年度資料 broadcast 至每日）
    daily["year"] = daily["date"].dt.year
    if not town_crop_annual.empty:
        daily = daily.merge(town_crop_annual, on="year", how="left")

    # Left join 生產成本（年度資料 broadcast 至每日）
    if cost_annual is not None and not cost_annual.empty:
        daily = daily.merge(cost_annual, on="year", how="left")

    # year 欄位僅作為合併用途，合併完畢後移除
    daily = daily.drop(columns=["year"])

    # 標記交易日（有交易行情資料的日期）
    trading_dates = set()
    if not trans_daily.empty:
        trading_dates.update(pd.to_datetime(trans_daily["date"]).dt.normalize())
    daily["is_trading_day"] = daily["date"].dt.normalize().isin(trading_dates)

    # 缺值填補策略
    price_cols = ["avg_price", "mid_price", "high_price", "low_price", "tap_avg_price"]
    volume_cols = ["total_volume", "tap_volume", "tap_amount"]
    count_cols = ["market_count", "variety_count", "tap_record_count"]

    # 價格欄位：以前值填補（假設非交易日價格不變）
    for col in price_cols:
        if col in daily.columns:
            daily[col] = daily[col].ffill()

    # 交易量與計數欄位：非交易日填 0
    for col in volume_cols + count_cols:
        if col in daily.columns:
            daily[col] = daily[col].fillna(0)

    logger.info("每日時間序列: %d 天 (%s ~ %s)", len(daily), min_date.date(), max_date.date())
    return daily


# ============================================================
# 第五組：特徵工程
# ============================================================

def add_lag_features(
    df: pd.DataFrame,
    target_col: str,
    lags: Optional[list[int]] = None,
) -> pd.DataFrame:
    """
    新增滯後特徵（lag features）。

    將目標欄位向後位移指定天數，產生歷史值特徵，
    供模型捕捉時間序列的自相關性。

    Parameters
    ----------
    df : pd.DataFrame
        時間序列 DataFrame（需已按日期排序）
    target_col : str
        目標欄位名稱（如 "avg_price"）
    lags : list[int] or None, optional
        滯後天數列表，預設 [1, 2, 3, 7, 14, 30]

    Returns
    -------
    pd.DataFrame
        加入滯後特徵欄位的 DataFrame，新欄位命名為 {target_col}_lag_{n}
    """
    if lags is None:
        lags = [1, 2, 3, 7, 14, 30]

    result = df.copy()
    for lag in lags:
        result[f"{target_col}_lag_{lag}"] = result[target_col].shift(lag)
    return result


def add_rolling_features(
    df: pd.DataFrame,
    target_col: str,
    windows: Optional[list[int]] = None,
) -> pd.DataFrame:
    """
    新增滾動統計特徵（rolling statistics）。

    計算目標欄位在不同視窗大小下的滾動平均值與標準差，
    用以捕捉趨勢與波動度。

    Parameters
    ----------
    df : pd.DataFrame
        時間序列 DataFrame
    target_col : str
        目標欄位名稱（如 "avg_price"）
    windows : list[int] or None, optional
        視窗大小列表（天），預設 [7, 14, 30]

    Returns
    -------
    pd.DataFrame
        加入滾動特徵欄位的 DataFrame，新欄位命名為
        {target_col}_rolling_mean_{w} 及 {target_col}_rolling_std_{w}
    """
    if windows is None:
        windows = [7, 14, 30]

    result = df.copy()
    for w in windows:
        rolling = result[target_col].rolling(window=w, min_periods=1)
        result[f"{target_col}_rolling_mean_{w}"] = rolling.mean()
        result[f"{target_col}_rolling_std_{w}"] = rolling.std().fillna(0)
    return result


def add_seasonal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    新增季節性特徵。

    包含日曆特徵（星期幾、月份、季度、年中第幾週、年中第幾天）
    以及正弦／餘弦週期編碼，讓模型能學習週期性模式。

    Parameters
    ----------
    df : pd.DataFrame
        含 'date' 欄位的 DataFrame

    Returns
    -------
    pd.DataFrame
        加入季節性特徵的 DataFrame，包含 day_of_week, month, quarter,
        week_of_year, day_of_year, is_monday, sin_month, cos_month,
        sin_day_of_year, cos_day_of_year
    """
    result = df.copy()
    dt = result["date"]

    # 日曆特徵
    result["day_of_week"] = dt.dt.dayofweek
    result["month"] = dt.dt.month
    result["quarter"] = dt.dt.quarter
    result["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    result["day_of_year"] = dt.dt.dayofyear

    # 休市日標記（農產品市場週一通常休市）
    result["is_monday"] = (dt.dt.dayofweek == 0).astype(int)

    # 週期編碼：以正弦／餘弦轉換，避免月份首尾不連續的問題
    result["sin_month"] = np.sin(2 * np.pi * result["month"] / 12)
    result["cos_month"] = np.cos(2 * np.pi * result["month"] / 12)
    result["sin_day_of_year"] = np.sin(2 * np.pi * result["day_of_year"] / 365)
    result["cos_day_of_year"] = np.cos(2 * np.pi * result["day_of_year"] / 365)

    return result


def add_price_change_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    新增價格變動特徵。

    計算不同時間尺度的價格變化率、短期波動度，以及
    交易量與價格的比值。

    Parameters
    ----------
    df : pd.DataFrame
        含 'avg_price' 和 'total_volume' 欄位的 DataFrame

    Returns
    -------
    pd.DataFrame
        加入價格變動特徵的 DataFrame，包含 price_pct_change_1d/7d/30d,
        price_volatility_7d, volume_price_ratio
    """
    result = df.copy()

    if "avg_price" in result.columns:
        # 1 日、7 日、30 日價格變化率
        result["price_pct_change_1d"] = result["avg_price"].pct_change(periods=1)
        result["price_pct_change_7d"] = result["avg_price"].pct_change(periods=7)
        result["price_pct_change_30d"] = result["avg_price"].pct_change(periods=30)

        # 7 日滾動波動度（日報酬率的標準差）
        daily_return = result["avg_price"].pct_change()
        result["price_volatility_7d"] = daily_return.rolling(window=7, min_periods=1).std()

    # 交易量與價格比值（量價比）
    if "avg_price" in result.columns and "total_volume" in result.columns:
        result["volume_price_ratio"] = (
            result["total_volume"] / result["avg_price"].replace(0, np.nan)
        )

    return result


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    統一特徵工程入口，依序執行所有特徵生成步驟。

    依序呼叫滯後特徵、滾動統計、季節性特徵與價格變動特徵，
    為後續的機器學習模型提供完整的輸入特徵。

    Parameters
    ----------
    df : pd.DataFrame
        每日時間序列 DataFrame（由 build_daily_time_series 產出）

    Returns
    -------
    pd.DataFrame
        加入所有衍生特徵的 DataFrame
    """
    result = df.copy()

    # 價格與交易量的滯後特徵
    if "avg_price" in result.columns:
        result = add_lag_features(result, "avg_price")
    if "total_volume" in result.columns:
        result = add_lag_features(result, "total_volume")

    # 價格與交易量的滾動統計特徵
    if "avg_price" in result.columns:
        result = add_rolling_features(result, "avg_price")
    if "total_volume" in result.columns:
        result = add_rolling_features(result, "total_volume")

    # 季節性特徵（日曆與週期編碼）
    if "date" in result.columns:
        result = add_seasonal_features(result)

    # 價格變動特徵（變化率、波動度、量價比）
    result = add_price_change_features(result)

    logger.info("特徵工程完成，共 %d 個欄位", len(result.columns))
    return result


# ============================================================
# 第六組：預警指標
# ============================================================

def compute_alert_metrics(
    df: pd.DataFrame,
    town_crop_annual: pd.DataFrame,
) -> pd.DataFrame:
    """
    計算預警指標，用於判斷供給異常與價格大幅下跌。

    包含供給指數（當年產量 / 5 年滾動平均產量）、面積成長率，
    以及 30 日價格跌幅百分比。

    Parameters
    ----------
    df : pd.DataFrame
        每日時間序列 DataFrame（含 avg_price 與 date 欄位）
    town_crop_annual : pd.DataFrame
        process_town_crop 輸出的年度農情資料

    Returns
    -------
    pd.DataFrame
        加入 supply_index, area_growth_pct, price_drop_pct 等預警欄位的 DataFrame
    """
    result = df.copy()

    # 供給指數：當年產量相對於 5 年滾動平均產量的比值
    if not town_crop_annual.empty and "total_production" in town_crop_annual.columns:
        tc = town_crop_annual.sort_values("year").copy()
        # 計算 5 年滾動平均產量（作為基準值）
        tc["rolling_5yr_production"] = tc["total_production"].rolling(
            window=5, min_periods=1,
        ).mean()

        # supply_index > 1 表示供給高於歷史均值，< 1 表示低於
        tc["supply_index"] = tc["total_production"] / tc["rolling_5yr_production"]

        # 種植面積年成長率（僅保留正值，負成長截斷為 0）
        tc["area_growth_pct"] = tc["total_planted_area"].pct_change()
        tc["area_growth_pct"] = tc["area_growth_pct"].clip(lower=0)

        # 將年度指標映射到每日資料
        year_metrics = tc[["year", "supply_index", "area_growth_pct"]].copy()
        result["_year"] = result["date"].dt.year
        result = result.merge(year_metrics, left_on="_year", right_on="year", how="left")
        result = result.drop(columns=["_year", "year"], errors="ignore")

    # 30 日價格跌幅百分比（僅保留正值，代表實際下跌幅度）
    if "avg_price" in result.columns:
        price_30d_ago = result["avg_price"].shift(30)
        raw_drop = (price_30d_ago - result["avg_price"]) / price_30d_ago
        result["price_drop_pct"] = raw_drop.clip(lower=0)

    logger.info("預警指標計算完成")
    return result


# ============================================================
# 第七組：模型資料集準備
# ============================================================

def prepare_prophet_dataset(
    df: pd.DataFrame,
    target: str = "avg_price",
) -> pd.DataFrame:
    """
    準備 Facebook Prophet 模型的輸入資料集。

    將時間序列轉為 Prophet 所需的 ds（日期）、y（目標值）格式，
    並加入選定的外部迴歸變數（regressors）。

    Parameters
    ----------
    df : pd.DataFrame
        每日時間序列 DataFrame（含 date 欄位與目標欄位）
    target : str, optional
        目標欄位名稱，預設 "avg_price"

    Returns
    -------
    pd.DataFrame
        含 ds, y 及選定 regressors 的 DataFrame，已移除目標值為 NaN 的列
    """
    if df.empty or target not in df.columns:
        return pd.DataFrame(columns=["ds", "y"])

    result = pd.DataFrame()
    result["ds"] = df["date"]
    result["y"] = df[target]

    # 加入選定的外部迴歸變數（交易量、休市日標記、季節性週期編碼）
    regressor_cols = [
        "total_volume", "tap_volume", "is_monday",
        "sin_month", "cos_month", "sin_day_of_year", "cos_day_of_year",
    ]
    for col in regressor_cols:
        if col in df.columns:
            result[col] = df[col].values

    # 移除目標值為 NaN 的列
    result = result.dropna(subset=["y"]).reset_index(drop=True)
    logger.info("Prophet 資料集: %d 筆", len(result))
    return result


def prepare_xgboost_dataset(
    df: pd.DataFrame,
    target: str = "avg_price",
    train_ratio: float = 0.7,
) -> dict[str, pd.DataFrame | pd.Series]:
    """
    準備 XGBoost 模型的訓練與測試資料集。

    以時間序列方式切割（非隨機抽樣），前 70% 為訓練集、
    後 30% 為測試集，確保不發生資料洩漏。

    Parameters
    ----------
    df : pd.DataFrame
        含特徵的每日時間序列 DataFrame
    target : str, optional
        目標欄位名稱，預設 "avg_price"
    train_ratio : float, optional
        訓練集比例，預設 0.7

    Returns
    -------
    dict[str, pd.DataFrame | pd.Series]
        包含四個鍵的字典：
        {"X_train": df, "y_train": series, "X_test": df, "y_test": series}
    """
    empty = {
        "X_train": pd.DataFrame(), "y_train": pd.Series(dtype=float),
        "X_test": pd.DataFrame(), "y_test": pd.Series(dtype=float),
    }
    if df.empty or target not in df.columns:
        return empty

    # 排除非特徵欄位（日期、目標值、交易日標記）
    exclude_cols = {"date", target, "is_trading_day"}
    feature_cols = [
        col for col in df.columns
        if col not in exclude_cols and df[col].dtype in [np.float64, np.int64, np.int32, float, int]
    ]

    # 移除全為 NaN 的特徵欄位，再以前向填補 + 零填補處理剩餘缺值
    subset = df[feature_cols + [target]].copy()
    all_nan_cols = [c for c in feature_cols if subset[c].isnull().all()]
    if all_nan_cols:
        logger.info("移除全為 NaN 的欄位 (%d 個): %s", len(all_nan_cols), all_nan_cols[:5])
        subset = subset.drop(columns=all_nan_cols)
        feature_cols = [c for c in feature_cols if c not in all_nan_cols]
    subset[feature_cols] = subset[feature_cols].ffill().fillna(0)
    subset = subset.dropna(subset=[target]).reset_index(drop=True)

    if subset.empty:
        return empty

    X = subset[feature_cols]
    y = subset[target]

    # 時間序列切割：前 train_ratio 為訓練集，其餘為測試集
    split_idx = int(len(X) * train_ratio)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    logger.info(
        "XGBoost 資料集: 訓練 %d 筆 / 測試 %d 筆 (%.0f/%.0f), %d 個特徵",
        len(X_train), len(X_test),
        train_ratio * 100, (1 - train_ratio) * 100,
        len(feature_cols),
    )
    return {
        "X_train": X_train.reset_index(drop=True),
        "y_train": y_train.reset_index(drop=True),
        "X_test": X_test.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
    }


# ============================================================
# 第八組：管線與 I/O
# ============================================================

def load_latest_raw_data(crop_name: str = "甘藍") -> dict[str, pd.DataFrame]:
    """
    從 data/raw/<crop_name>/ 讀取最新的原始資料。

    依時間戳排序，取各來源最新的 CSV 檔案。優先搜尋作物專屬子目錄，
    若不存在則回退至舊的平層目錄。

    Parameters
    ----------
    crop_name : str, optional
        作物名稱（檔名中的名稱），預設 "甘藍"

    Returns
    -------
    dict[str, pd.DataFrame]
        包含四個來源的字典：
        {"transactions": df, "town_crop": df, "tap": df, "cost": df}
    """
    crop_dir = config.raw_dir_for(crop_name)
    fallback_dir = config.RAW_DATA_DIR
    result = {}

    for source in ["transactions", "town_crop", "tap", "cost"]:
        pattern = f"{source}_{crop_name}_*.csv"
        # 排除分季 chunk 檔案（檔名含 Q，如 2023Q2）
        files = sorted(
            (f for f in crop_dir.glob(pattern) if "Q" not in f.stem.split("_")[-1]),
            reverse=True,
        ) if crop_dir.exists() else []

        # 若作物專屬目錄找不到，回退至舊的平層目錄
        if not files:
            files = sorted(
                (f for f in fallback_dir.glob(pattern) if "Q" not in f.stem.split("_")[-1]),
                reverse=True,
            )

        if files:
            # 取時間戳最新的檔案（排序後第一個）
            filepath = files[0]
            result[source] = pd.read_csv(filepath)
            logger.info("讀取 %s: %s（%d 筆）", source, filepath.name, len(result[source]))
        else:
            result[source] = pd.DataFrame()
            logger.warning("找不到 %s 的原始資料", source)

    return result


def process_all(
    raw_data: dict[str, pd.DataFrame],
    crop_name: str = "甘藍",
) -> dict[str, pd.DataFrame]:
    """
    串接所有處理步驟的完整管線。

    依序執行：日期標準化 -> 每日聚合 -> 農情調查處理 ->
    生產成本處理 -> 時間序列合併 -> 特徵工程 -> 預警指標 ->
    模型資料集準備。

    Parameters
    ----------
    raw_data : dict[str, pd.DataFrame]
        load_latest_raw_data 或 fetch_all_data 回傳的原始資料字典
    crop_name : str, optional
        作物 API 名稱（用於 town_crop 篩選），預設 "甘藍"

    Returns
    -------
    dict[str, pd.DataFrame]
        包含所有處理結果的字典：
        - "daily": 完整每日時間序列（含所有特徵與預警指標）
        - "prophet_price": Prophet 價格預測資料集
        - "prophet_volume": Prophet 交易量預測資料集
        - "xgboost_price_X_train/y_train/X_test/y_test": XGBoost 價格資料集
        - "xgboost_volume_X_train/y_train/X_test/y_test": XGBoost 交易量資料集
        - "town_crop_annual": 年度農情調查資料
        - "cost_annual": 年度生產成本資料
    """
    logger.info("開始資料處理管線: %s", crop_name)

    # Step 1: 日期標準化（將字串日期轉為 datetime64）
    trans = normalize_transaction_dates(raw_data.get("transactions", pd.DataFrame()))
    tap = normalize_tap_dates(raw_data.get("tap", pd.DataFrame()))

    # Step 2: 每日聚合（跨市場、跨品種加權平均）
    trans_daily = aggregate_daily_transactions(trans)
    tap_daily = aggregate_daily_tap(tap)

    # Step 3: 農情調查處理（年度全國種植面積與產量）
    town_crop_annual = process_town_crop(
        raw_data.get("town_crop", pd.DataFrame()),
        crop_name=crop_name,
    )

    # Step 3b: 生產成本處理（年度成本摘要）
    cost_annual = process_cost_data(raw_data.get("cost", pd.DataFrame()))

    # Step 4: 合併為連續每日時間序列
    daily = build_daily_time_series(trans_daily, tap_daily, town_crop_annual, cost_annual)

    if daily.empty:
        logger.warning("時間序列為空，跳過特徵工程")
        empty_df = pd.DataFrame()
        empty_s = pd.Series(dtype=float)
        return {
            "daily": daily,
            "prophet_price": pd.DataFrame(columns=["ds", "y"]),
            "prophet_volume": pd.DataFrame(columns=["ds", "y"]),
            "xgboost_price_X_train": empty_df, "xgboost_price_y_train": empty_s,
            "xgboost_price_X_test": empty_df, "xgboost_price_y_test": empty_s,
            "xgboost_volume_X_train": empty_df, "xgboost_volume_y_train": empty_s,
            "xgboost_volume_X_test": empty_df, "xgboost_volume_y_test": empty_s,
            "town_crop_annual": town_crop_annual,
            "cost_annual": cost_annual,
        }

    # Step 5: 特徵工程（滯後、滾動、季節性、價格變動）
    daily = engineer_features(daily)

    # Step 6: 預警指標（供給指數、價格跌幅）
    daily = compute_alert_metrics(daily, town_crop_annual)

    # Step 7: 模型資料集準備（Prophet 與 XGBoost）
    prophet_price = prepare_prophet_dataset(daily, target="avg_price")
    prophet_volume = prepare_prophet_dataset(daily, target="total_volume")
    xgb_price = prepare_xgboost_dataset(daily, target="avg_price", train_ratio=0.7)
    xgb_volume = prepare_xgboost_dataset(daily, target="total_volume", train_ratio=0.7)

    logger.info("資料處理管線完成")
    return {
        "daily": daily,
        "prophet_price": prophet_price,
        "prophet_volume": prophet_volume,
        "xgboost_price_X_train": xgb_price["X_train"],
        "xgboost_price_y_train": xgb_price["y_train"],
        "xgboost_price_X_test": xgb_price["X_test"],
        "xgboost_price_y_test": xgb_price["y_test"],
        "xgboost_volume_X_train": xgb_volume["X_train"],
        "xgboost_volume_y_train": xgb_volume["y_train"],
        "xgboost_volume_X_test": xgb_volume["X_test"],
        "xgboost_volume_y_test": xgb_volume["y_test"],
        "town_crop_annual": town_crop_annual,
        "cost_annual": cost_annual,
    }


def save_processed_data(
    processed: dict,
    crop_name: str = "甘藍",
) -> None:
    """
    將處理後的資料存入 data/processed/<crop_name>/ 目錄。

    遍歷 process_all 回傳的字典，將每個 DataFrame 或 Series
    存為獨立的 CSV 檔案，以 utf-8-sig 編碼確保 Excel 相容。

    Parameters
    ----------
    processed : dict
        process_all 回傳的字典（值為 DataFrame 或 Series）
    crop_name : str, optional
        作物名稱（用於目錄路徑與檔名），預設 "甘藍"
    """
    out_dir = config.processed_dir_for(crop_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for key, data in processed.items():
        if isinstance(data, (pd.DataFrame, pd.Series)):
            if len(data) > 0:
                filename = f"{key}_{crop_name}_{timestamp}.csv"
                if isinstance(data, pd.Series):
                    # Series 需指定 header 名稱
                    data.to_csv(
                        out_dir / filename,
                        index=False, encoding="utf-8-sig",
                        header=[key.split("_")[-1]],
                    )
                else:
                    data.to_csv(
                        out_dir / filename,
                        index=False, encoding="utf-8-sig",
                    )
                logger.info("已儲存 %s: %d 筆", key, len(data))
