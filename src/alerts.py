"""
=============================================================================
 模組名稱：alerts
 檔案說明：三色燈號預警系統，根據供給指數、價格跌幅、面積增幅三項指標
          計算個別與整體警示等級（綠燈＝正常、黃燈＝注意、紅燈＝警戒、
          未知＝資料不足），並提供格式化繁體中文預警訊息功能。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

import math
from enum import Enum

import pandas as pd

import config


class AlertLevel(Enum):
    """
    預警燈號等級列舉。

    定義四種燈號狀態，用於表達農產品產銷風險程度。
    """

    GREEN = "green"      # 正常
    YELLOW = "yellow"    # 注意
    RED = "red"          # 警戒
    UNKNOWN = "unknown"  # 資料不足


# 燈號嚴重度排序（數值越高代表越嚴重，用於比較取最高等級）
_SEVERITY = {
    AlertLevel.UNKNOWN: 0,
    AlertLevel.GREEN: 1,
    AlertLevel.YELLOW: 2,
    AlertLevel.RED: 3,
}

# 燈號對應中文標籤，供訊息顯示使用
ALERT_LABELS = {
    AlertLevel.GREEN: "正常",
    AlertLevel.YELLOW: "注意",
    AlertLevel.RED: "警戒",
    AlertLevel.UNKNOWN: "資料不足",
}

# 指標代碼對應中文名稱
INDICATOR_NAMES = {
    "supply_index": "供給指數",
    "price_drop_pct": "價格跌幅",
    "area_growth_pct": "面積成長",
}


def compute_indicator_alert(
    value: float,
    thresholds: dict[str, float],
) -> AlertLevel:
    """
    根據閾值判斷單一指標的燈號等級。

    Parameters
    ----------
    value : float
        指標數值（如供給指數 1.15）
    thresholds : dict[str, float]
        閾值字典，格式為 {"green": float, "yellow": float}，
        小於等於 green 為綠燈，小於等於 yellow 為黃燈，超過則為紅燈

    Returns
    -------
    AlertLevel
        該指標對應的燈號等級
    """
    # 處理缺值情況：None 或 NaN 回傳 UNKNOWN
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return AlertLevel.UNKNOWN

    green_limit = thresholds["green"]
    yellow_limit = thresholds["yellow"]

    # 依閾值由低到高判定燈號
    if value <= green_limit:
        return AlertLevel.GREEN
    elif value <= yellow_limit:
        return AlertLevel.YELLOW
    else:
        return AlertLevel.RED


def evaluate_daily_alerts(df: pd.DataFrame) -> pd.DataFrame:
    """
    對每日資料逐列計算各指標燈號與整體燈號。

    Parameters
    ----------
    df : pd.DataFrame
        須包含 supply_index、price_drop_pct、area_growth_pct 等欄位的 DataFrame

    Returns
    -------
    pd.DataFrame
        新增 supply_alert、price_alert、area_alert、overall_alert 欄位後的 DataFrame
    """
    result = df.copy()
    thresholds = config.ALERT_THRESHOLDS

    # 指標欄位與對應燈號欄位的對照表
    indicator_map = {
        "supply_index": "supply_alert",
        "price_drop_pct": "price_alert",
        "area_growth_pct": "area_alert",
    }

    # 逐一計算各指標的燈號
    for indicator, alert_col in indicator_map.items():
        if indicator in result.columns:
            result[alert_col] = result[indicator].apply(
                lambda v, t=thresholds[indicator]: compute_indicator_alert(v, t)
            )
        else:
            # 若該指標欄位不存在，統一標記為 UNKNOWN
            result[alert_col] = AlertLevel.UNKNOWN

    # 整體燈號：任一指標為 RED 即為 RED，否則取嚴重度最高者
    alert_cols = list(indicator_map.values())

    def _overall(row: pd.Series) -> AlertLevel:
        """取單列所有指標燈號中最嚴重的等級。"""
        levels = [row[col] for col in alert_cols]
        if AlertLevel.RED in levels:
            return AlertLevel.RED
        return max(levels, key=lambda lv: _SEVERITY[lv])

    result["overall_alert"] = result.apply(_overall, axis=1)
    return result


def get_latest_alert_status(df: pd.DataFrame) -> dict:
    """
    取得最新一筆交易日的預警摘要資訊。

    Parameters
    ----------
    df : pd.DataFrame
        經 evaluate_daily_alerts 處理後的 DataFrame（須已依日期排序）

    Returns
    -------
    dict
        包含以下欄位的字典：
        - date : str — 日期字串
        - overall_alert : AlertLevel — 整體燈號
        - indicators : dict — 各指標的數值、燈號與標籤
        - message : str — 格式化後的中文預警訊息
    """
    # 空資料集直接回傳預設值
    if df.empty:
        return {
            "date": None,
            "overall_alert": AlertLevel.UNKNOWN,
            "indicators": {
                name: {"value": None, "alert": AlertLevel.UNKNOWN, "label": ALERT_LABELS[AlertLevel.UNKNOWN]}
                for name in INDICATOR_NAMES
            },
            "message": "無可用資料",
        }

    # 取最新一筆（假設已依日期排序）
    latest = df.iloc[-1]

    # 組裝各指標的摘要資訊
    indicators = {}
    for indicator in INDICATOR_NAMES:
        value = latest.get(indicator)
        # 將 NaN 轉為 None，方便後續統一處理
        if isinstance(value, float) and math.isnan(value):
            value = None

        alert_col = indicator.replace("_index", "_alert").replace("_pct", "_alert")
        # 修正欄位名稱對應（上方替換規則不一定正確，故用明確映射）
        col_map = {
            "supply_index": "supply_alert",
            "price_drop_pct": "price_alert",
            "area_growth_pct": "area_alert",
        }
        alert = latest.get(col_map[indicator], AlertLevel.UNKNOWN)

        indicators[indicator] = {
            "value": value,
            "alert": alert,
            "label": ALERT_LABELS[alert],
        }

    overall = latest.get("overall_alert", AlertLevel.UNKNOWN)
    date_val = latest.get("date")
    date_str = str(date_val)[:10] if date_val is not None else None

    return {
        "date": date_str,
        "overall_alert": overall,
        "indicators": indicators,
        "message": format_alert_message({
            "date": date_str,
            "overall_alert": overall,
            "indicators": indicators,
        }),
    }


def format_alert_message(alert_status: dict) -> str:
    """
    將預警摘要格式化為繁體中文預警訊息字串。

    Parameters
    ----------
    alert_status : dict
        由 get_latest_alert_status 回傳的字典（不含 message 欄位），
        須包含 date、overall_alert、indicators 三個鍵

    Returns
    -------
    str
        多行繁體中文預警訊息，包含日期、整體燈號及各指標數值與燈號
    """
    overall = alert_status["overall_alert"]
    date_str = alert_status.get("date", "未知")

    lines = [f"[{date_str}] 整體預警：{ALERT_LABELS[overall]}"]

    # 逐一列出各指標的數值與燈號
    for indicator, info in alert_status["indicators"].items():
        name = INDICATOR_NAMES[indicator]
        if info["value"] is not None:
            # 百分比指標以百分比格式顯示，其餘以小數顯示
            if indicator == "price_drop_pct" or indicator == "area_growth_pct":
                val_str = f"{info['value']:.1%}"
            else:
                val_str = f"{info['value']:.2f}"
        else:
            val_str = "N/A"
        lines.append(f"  {name}: {val_str} ({info['label']})")

    return "\n".join(lines)
