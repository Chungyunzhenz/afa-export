"""
=============================================================================
 模組名稱：cost_predictor
 檔案說明：成本分析與損益預測模組。包含損益平衡警示（比較市場均價與
          生產成本）、利潤率預測、成本結構趨勢分析、種植 ROI 模擬、
          成本敏感度分析（參數掃描）。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


# ============================================================
# a) 損益平衡預警
# ============================================================

def breakeven_alert(
    cost_annual: pd.DataFrame,
    daily: pd.DataFrame,
    recent_days: int = 30,
) -> dict:
    """
    比較近期市場均價與每公斤生產成本，判斷損益平衡預警等級。

    以最新年度的 cost_per_kg 為基準，與近 N 個交易日的平均價格比較，
    計算利潤空間並以線性回歸估計價格趨勢，推算觸及損益平衡的天數。

    Parameters
    ----------
    cost_annual : pd.DataFrame
        年度成本 DataFrame，需含 year、cost_per_kg 欄位
    daily : pd.DataFrame
        每日時間序列 DataFrame，需含 date、avg_price 欄位
    recent_days : int
        計算近期均價的天數（預設 30）

    Returns
    -------
    dict
        包含以下欄位：
        - alert_level : str — 預警等級（"RED" / "YELLOW" / "GREEN" / "UNKNOWN"）
        - latest_cost_per_kg : float — 最新年度每公斤成本
        - cost_year : int — 成本資料年度
        - recent_avg_price : float — 近期平均售價
        - margin : float — 價差（售價 - 成本）
        - margin_pct : float — 利潤率百分比
        - trend_slope : float — 價格日趨勢斜率（元/天）
        - estimated_days_to_breach : int or None — 預估觸及損益平衡天數
    """
    # 取得最新年度的每公斤成本
    cost_sorted = cost_annual.dropna(subset=["cost_per_kg"]).sort_values("year")
    if cost_sorted.empty:
        return {
            "alert_level": "UNKNOWN", "latest_cost_per_kg": None,
            "cost_year": None,
            "recent_avg_price": None, "margin": None, "margin_pct": None,
            "trend_slope": None, "estimated_days_to_breach": None,
        }

    latest_cost = cost_sorted.iloc[-1]["cost_per_kg"]
    latest_cost_year = int(cost_sorted.iloc[-1]["year"])

    # 篩選有交易價格的資料
    trading = daily[daily["avg_price"].notna()].copy()
    if trading.empty:
        return {
            "alert_level": "UNKNOWN", "latest_cost_per_kg": latest_cost,
            "cost_year": latest_cost_year,
            "recent_avg_price": None, "margin": None, "margin_pct": None,
            "trend_slope": None, "estimated_days_to_breach": None,
        }

    # 取最近 N 日的交易資料計算均價
    recent = trading.tail(recent_days)
    recent_avg = recent["avg_price"].mean()
    margin = recent_avg - latest_cost
    margin_pct = margin / latest_cost * 100 if latest_cost > 0 else None

    # 以線性回歸估計價格趨勢斜率
    X = np.arange(len(recent)).reshape(-1, 1)
    y = recent["avg_price"].values
    reg = LinearRegression().fit(X, y)
    slope = reg.coef_[0]

    # 若價格呈下降趨勢且目前仍有利潤，推算幾天後會觸及損益平衡
    estimated_days: Optional[int] = None
    if slope < 0 and recent_avg > latest_cost:
        current_price = recent["avg_price"].iloc[-1]
        if current_price > latest_cost:
            estimated_days = int((current_price - latest_cost) / abs(slope))

    # 根據利潤率決定預警等級
    if margin_pct is not None:
        if margin_pct < 0:
            alert_level = "RED"         # 虧損：售價低於成本
        elif margin_pct < 20:
            alert_level = "YELLOW"      # 警戒：利潤空間偏低
        else:
            alert_level = "GREEN"       # 安全：利潤空間充足
    else:
        alert_level = "UNKNOWN"

    return {
        "alert_level": alert_level,
        "latest_cost_per_kg": round(latest_cost, 2),
        "cost_year": latest_cost_year,
        "recent_avg_price": round(recent_avg, 2),
        "margin": round(margin, 2),
        "margin_pct": round(margin_pct, 1) if margin_pct is not None else None,
        "trend_slope": round(slope, 4),
        "estimated_days_to_breach": estimated_days,
    }


# ============================================================
# b) 利潤率預測
# ============================================================

def profit_margin_forecast(
    cost_annual: pd.DataFrame,
    daily: pd.DataFrame,
    forecast_years: int = 3,
) -> pd.DataFrame:
    """
    以線性回歸預測未來數年的成本與售價，推算利潤率趨勢。

    成本端：對歷年 cost_per_kg 做線性回歸外推。
    售價端：對歷年平均售價做線性回歸外推。
    利潤 = 預測售價 - 預測成本。

    Parameters
    ----------
    cost_annual : pd.DataFrame
        年度成本 DataFrame，需含 year、cost_per_kg 欄位
    daily : pd.DataFrame
        每日時間序列 DataFrame，需含 date、avg_price 欄位
    forecast_years : int
        預測未來年數（預設 3）

    Returns
    -------
    pd.DataFrame
        包含 year, type（歷史/預測）, projected_cost_per_kg,
        projected_avg_price, projected_profit_per_kg, profit_margin_pct。
        DataFrame.attrs 中附帶迴歸斜率與 R² 資訊。
    """
    cost_valid = cost_annual.dropna(subset=["cost_per_kg"]).sort_values("year")
    if cost_valid.empty or daily.empty:
        return pd.DataFrame(columns=[
            "year", "type", "projected_cost_per_kg", "projected_avg_price",
            "projected_profit_per_kg", "profit_margin_pct",
        ])

    # 對歷年每公斤成本建立線性回歸模型
    cost_years = cost_valid["year"].values.reshape(-1, 1)
    cost_values = cost_valid["cost_per_kg"].values
    cost_reg = LinearRegression().fit(cost_years, cost_values)

    # 計算歷年平均售價並建立線性回歸模型
    price_df = daily[daily["avg_price"].notna()].copy()
    price_df["year"] = pd.to_datetime(price_df["date"]).dt.year
    annual_price = price_df.groupby("year")["avg_price"].mean().reset_index()
    annual_price.columns = ["year", "annual_avg_price"]

    price_years = annual_price["year"].values.reshape(-1, 1)
    price_values = annual_price["annual_avg_price"].values
    price_reg = LinearRegression().fit(price_years, price_values)

    # 產生歷史 + 預測年份範圍
    last_year = int(max(cost_valid["year"].max(), annual_price["year"].max()))
    all_years = list(range(int(cost_valid["year"].min()), last_year + forecast_years + 1))

    rows = []
    for yr in all_years:
        yr_arr = np.array([[yr]])
        proj_cost = cost_reg.predict(yr_arr)[0]
        proj_price = price_reg.predict(yr_arr)[0]

        is_historical = yr <= last_year
        row_type = "歷史" if is_historical else "預測"

        # 歷史年份優先使用實際值
        actual_cost = cost_valid[cost_valid["year"] == yr]["cost_per_kg"]
        actual_price = annual_price[annual_price["year"] == yr]["annual_avg_price"]
        if not actual_cost.empty:
            proj_cost = actual_cost.iloc[0]
        if not actual_price.empty:
            proj_price = actual_price.iloc[0]

        proj_profit = proj_price - proj_cost
        margin_pct = (proj_profit / proj_cost * 100) if proj_cost > 0 else None

        rows.append({
            "year": yr, "type": row_type,
            "projected_cost_per_kg": round(proj_cost, 2),
            "projected_avg_price": round(proj_price, 2),
            "projected_profit_per_kg": round(proj_profit, 2),
            "profit_margin_pct": round(margin_pct, 1) if margin_pct is not None else None,
        })

    # 將迴歸模型資訊附加到 DataFrame 的 attrs 屬性中
    result = pd.DataFrame(rows)
    result.attrs["cost_slope"] = round(cost_reg.coef_[0], 4)
    result.attrs["cost_r2"] = round(cost_reg.score(cost_years, cost_values), 4)
    result.attrs["price_slope"] = round(price_reg.coef_[0], 4)
    result.attrs["price_r2"] = round(price_reg.score(price_years, price_values), 4)
    return result


# ============================================================
# c) 成本結構趨勢分析
# ============================================================

def cost_structure_trend(cost_annual: pd.DataFrame) -> pd.DataFrame:
    """
    分析各成本項目的年度趨勢、複合年均成長率（CAGR）、佔比。

    計算種子、肥料、農藥、人工、機械各成本項目的 CAGR、
    佔總成本平均比例，並標示成長最快的項目。

    Parameters
    ----------
    cost_annual : pd.DataFrame
        年度成本 DataFrame，需含 year, cost_total,
        cost_seed, cost_fertilizer, cost_pesticide, cost_labor, cost_machine

    Returns
    -------
    pd.DataFrame
        包含 component, label, first_year, last_year,
        first_value, last_value, cagr_pct, avg_share_pct, is_fastest
    """
    # 成本項目對應中文標籤
    components = {
        "cost_seed": "種苗費",
        "cost_fertilizer": "肥料費",
        "cost_pesticide": "農藥費",
        "cost_labor": "人工費",
        "cost_machine": "機械/包工費",
    }

    cost_sorted = cost_annual.sort_values("year").copy()
    rows = []

    for col, label in components.items():
        if col not in cost_sorted.columns:
            continue
        valid = cost_sorted.dropna(subset=[col, "cost_total"])
        if len(valid) < 2:
            continue

        first_row = valid.iloc[0]
        last_row = valid.iloc[-1]
        first_val = first_row[col]
        last_val = last_row[col]
        n_years = last_row["year"] - first_row["year"]

        if n_years <= 0 or first_val <= 0:
            continue

        # 計算複合年均成長率 (CAGR)
        cagr = (last_val / first_val) ** (1 / n_years) - 1
        # 計算該項目佔總成本的平均比例
        shares = valid[col] / valid["cost_total"]
        avg_share = shares.mean()

        rows.append({
            "component": col, "label": label,
            "first_year": int(first_row["year"]),
            "last_year": int(last_row["year"]),
            "first_value": round(first_val, 0),
            "last_value": round(last_val, 0),
            "cagr_pct": round(cagr * 100, 2),
            "avg_share_pct": round(avg_share * 100, 1),
        })

    if not rows:
        return pd.DataFrame(columns=[
            "component", "label", "first_year", "last_year",
            "first_value", "last_value", "cagr_pct", "avg_share_pct", "is_fastest",
        ])

    # 標記 CAGR 最高的成本項目
    result = pd.DataFrame(rows)
    max_cagr_idx = result["cagr_pct"].idxmax()
    result["is_fastest"] = False
    result.loc[max_cagr_idx, "is_fastest"] = True
    return result


# ============================================================
# d) 種植收益模擬
# ============================================================

def planting_roi_simulation(
    cost_annual: pd.DataFrame,
    town_crop_annual: pd.DataFrame,
    daily: pd.DataFrame,
    planned_area_hectares: float,
    recent_days: int = 30,
) -> dict:
    """
    模擬指定面積的種植收益與投資報酬率（ROI）。

    以最新年度的平均產量、近期市場均價、最新每公斤成本推算
    預期產量、營收、成本、利潤與 ROI。

    Parameters
    ----------
    cost_annual : pd.DataFrame
        年度成本 DataFrame，需含 cost_per_kg 欄位
    town_crop_annual : pd.DataFrame
        年度農情 DataFrame，需含 avg_yield_per_hectare 欄位
    daily : pd.DataFrame
        每日時間序列 DataFrame，需含 avg_price 欄位
    planned_area_hectares : float
        計畫種植面積（公頃）
    recent_days : int
        計算近期均價的天數（預設 30）

    Returns
    -------
    dict
        包含 planned_area_ha, avg_yield_per_ha, expected_production_kg,
        recent_avg_price, expected_revenue, cost_per_kg, expected_cost,
        expected_profit, roi_pct
    """
    # 取得最新年度的每公頃平均產量
    town_sorted = town_crop_annual.dropna(subset=["avg_yield_per_hectare"]).sort_values("year")
    avg_yield = town_sorted.iloc[-1]["avg_yield_per_hectare"] if not town_sorted.empty else None

    # 取得最新年度的每公斤生產成本
    cost_sorted = cost_annual.dropna(subset=["cost_per_kg"]).sort_values("year")
    cost_per_kg = cost_sorted.iloc[-1]["cost_per_kg"] if not cost_sorted.empty else None

    # 計算近期市場均價
    trading = daily[daily["avg_price"].notna()]
    recent_avg_price = trading.tail(recent_days)["avg_price"].mean() if not trading.empty else None

    # 推算預期產量、營收與成本
    expected_production = planned_area_hectares * avg_yield if avg_yield is not None else None
    expected_revenue = expected_production * recent_avg_price if (expected_production is not None and recent_avg_price is not None) else None
    expected_cost = expected_production * cost_per_kg if (expected_production is not None and cost_per_kg is not None) else None

    # 計算利潤與 ROI
    if expected_revenue is not None and expected_cost is not None:
        expected_profit = expected_revenue - expected_cost
        roi_pct = (expected_profit / expected_cost * 100) if expected_cost > 0 else None
    else:
        expected_profit = None
        roi_pct = None

    return {
        "planned_area_ha": planned_area_hectares,
        "avg_yield_per_ha": round(avg_yield, 1) if avg_yield is not None else None,
        "expected_production_kg": round(expected_production, 0) if expected_production is not None else None,
        "recent_avg_price": round(recent_avg_price, 2) if recent_avg_price is not None else None,
        "expected_revenue": round(expected_revenue, 0) if expected_revenue is not None else None,
        "cost_per_kg": round(cost_per_kg, 2) if cost_per_kg is not None else None,
        "expected_cost": round(expected_cost, 0) if expected_cost is not None else None,
        "expected_profit": round(expected_profit, 0) if expected_profit is not None else None,
        "roi_pct": round(roi_pct, 1) if roi_pct is not None else None,
    }


# ============================================================
# e) 成本敏感度分析
# ============================================================

def cost_sensitivity_analysis(cost_annual: pd.DataFrame) -> pd.DataFrame:
    """
    分析各成本項目變動對利潤的影響（參數掃描法）。

    以最新年度為基準，模擬各成本項目 ±10%、±20% 變動時，
    對總成本與利潤的影響程度，找出影響最大的成本因子。

    Parameters
    ----------
    cost_annual : pd.DataFrame
        年度成本 DataFrame，需含 cost_total，以及各成本項目欄位

    Returns
    -------
    pd.DataFrame
        包含 component, label, base_value, change_pct,
        delta, new_total_cost, new_profit, profit_change, profit_change_pct。
        DataFrame.attrs 中附帶 max_impact_component 與 max_impact_label。
    """
    # 成本項目對應中文標籤
    components = {
        "cost_seed": "種苗費",
        "cost_fertilizer": "肥料費",
        "cost_pesticide": "農藥費",
        "cost_labor": "人工費",
        "cost_machine": "機械/包工費",
    }
    # 模擬的變動幅度
    change_pcts = [-0.20, -0.10, 0.10, 0.20]

    # 取最新年度資料作為基準
    cost_sorted = cost_annual.sort_values("year")
    latest = cost_sorted.iloc[-1]
    base_total = latest["cost_total"]
    base_profit = latest.get("profit", None)

    # 若無利潤欄位，嘗試以總營收減總成本推算
    if base_profit is None or (isinstance(base_profit, float) and np.isnan(base_profit)):
        gross_rev = latest.get("gross_revenue", None)
        if gross_rev is not None and not (isinstance(gross_rev, float) and np.isnan(gross_rev)):
            base_profit = gross_rev - base_total
        else:
            base_profit = 0.0

    rows = []
    for col, label in components.items():
        if col not in latest.index:
            continue
        base_val = latest[col]
        if pd.isna(base_val):
            continue
        # 對每個變動幅度計算新的總成本與利潤
        for pct in change_pcts:
            delta = base_val * pct
            new_total = base_total + delta
            new_profit = base_profit - delta
            profit_change = new_profit - base_profit
            profit_change_pct = (profit_change / abs(base_profit) * 100) if base_profit != 0 else None
            rows.append({
                "component": col, "label": label,
                "base_value": round(base_val, 0),
                "change_pct": f"{pct:+.0%}",
                "delta": round(delta, 0),
                "new_total_cost": round(new_total, 0),
                "new_profit": round(new_profit, 0),
                "profit_change": round(profit_change, 0),
                "profit_change_pct": round(profit_change_pct, 1) if profit_change_pct is not None else None,
            })

    result = pd.DataFrame(rows)
    # 找出在 +20% 變動下對利潤影響最大的成本項目
    if not result.empty:
        impact = (
            result[result["change_pct"] == "+20%"]
            .set_index("component")["profit_change"]
            .abs()
        )
        result.attrs["max_impact_component"] = impact.idxmax() if not impact.empty else None
        result.attrs["max_impact_label"] = components.get(impact.idxmax(), "") if not impact.empty else None
    return result
