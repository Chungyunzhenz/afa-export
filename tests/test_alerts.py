"""
=============================================================================
 模組名稱：test_alerts
 檔案說明：預警邏輯模組的單元測試，涵蓋單一指標警示計算、整體警示邏輯
           （含 RED/YELLOW/GREEN/UNKNOWN 判斷）、最新預警狀態取得、
           預警訊息格式化，以及各種邊界條件處理。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

import math

import pandas as pd
import pytest

from src.alerts import (
    ALERT_LABELS,
    INDICATOR_NAMES,
    AlertLevel,
    compute_indicator_alert,
    evaluate_daily_alerts,
    format_alert_message,
    get_latest_alert_status,
)


# === 單一指標燈號判斷測試 ===

class TestComputeIndicatorAlert:
    """單一指標燈號判斷測試。"""

    # 測試用門檻：green <= 1.1，yellow <= 1.2，> 1.2 為 red
    THRESHOLDS = {"green": 1.1, "yellow": 1.2}

    def test_indicator_green(self):
        """正常值應回傳 GREEN。"""
        assert compute_indicator_alert(0.9, self.THRESHOLDS) == AlertLevel.GREEN
        assert compute_indicator_alert(1.1, self.THRESHOLDS) == AlertLevel.GREEN

    def test_indicator_yellow(self):
        """注意值應回傳 YELLOW。"""
        assert compute_indicator_alert(1.15, self.THRESHOLDS) == AlertLevel.YELLOW
        assert compute_indicator_alert(1.2, self.THRESHOLDS) == AlertLevel.YELLOW

    def test_indicator_red(self):
        """警戒值應回傳 RED。"""
        assert compute_indicator_alert(1.21, self.THRESHOLDS) == AlertLevel.RED
        assert compute_indicator_alert(2.0, self.THRESHOLDS) == AlertLevel.RED

    def test_indicator_nan(self):
        """NaN 應回傳 UNKNOWN。"""
        assert compute_indicator_alert(float("nan"), self.THRESHOLDS) == AlertLevel.UNKNOWN

    def test_indicator_none(self):
        """None 應回傳 UNKNOWN。"""
        assert compute_indicator_alert(None, self.THRESHOLDS) == AlertLevel.UNKNOWN

    def test_indicator_zero(self):
        """零值應回傳 GREEN。"""
        assert compute_indicator_alert(0.0, self.THRESHOLDS) == AlertLevel.GREEN

    def test_boundary_exact_green(self):
        """剛好等於 green 門檻值應為 GREEN。"""
        assert compute_indicator_alert(1.1, self.THRESHOLDS) == AlertLevel.GREEN

    def test_boundary_just_above_green(self):
        """略超過 green 門檻但未達 yellow 門檻應為 YELLOW。"""
        assert compute_indicator_alert(1.100001, self.THRESHOLDS) == AlertLevel.YELLOW


# === 每日燈號計算測試 ===

class TestEvaluateDailyAlerts:
    """每日整體燈號計算邏輯測試。"""

    def _make_df(self, rows: list[dict]) -> pd.DataFrame:
        """輔助方法：從字典列表建立 DataFrame。"""
        return pd.DataFrame(rows)

    def test_overall_any_red(self):
        """任一指標 RED 則整體應為 RED。"""
        df = self._make_df([{
            "date": "2026-03-01",
            "supply_index": 0.9,       # GREEN
            "price_drop_pct": 0.25,     # RED (> 0.20)
            "area_growth_pct": 0.05,    # GREEN
        }])
        result = evaluate_daily_alerts(df)
        assert result.iloc[0]["overall_alert"] == AlertLevel.RED

    def test_overall_max_level(self):
        """無 RED 時取最高等級（YELLOW > GREEN）。"""
        df = self._make_df([{
            "date": "2026-03-01",
            "supply_index": 0.9,       # GREEN
            "price_drop_pct": 0.15,     # YELLOW
            "area_growth_pct": 0.05,    # GREEN
        }])
        result = evaluate_daily_alerts(df)
        assert result.iloc[0]["overall_alert"] == AlertLevel.YELLOW

    def test_all_green(self):
        """全部 GREEN 則整體為 GREEN。"""
        df = self._make_df([{
            "date": "2026-03-01",
            "supply_index": 0.9,
            "price_drop_pct": 0.05,
            "area_growth_pct": 0.05,
        }])
        result = evaluate_daily_alerts(df)
        assert result.iloc[0]["overall_alert"] == AlertLevel.GREEN

    def test_all_nan(self):
        """全部 NaN 則整體為 UNKNOWN。"""
        df = self._make_df([{
            "date": "2026-03-01",
            "supply_index": float("nan"),
            "price_drop_pct": float("nan"),
            "area_growth_pct": float("nan"),
        }])
        result = evaluate_daily_alerts(df)
        assert result.iloc[0]["overall_alert"] == AlertLevel.UNKNOWN

    def test_missing_columns(self):
        """缺少指標欄位時該指標應為 UNKNOWN。"""
        df = self._make_df([{"date": "2026-03-01", "price_drop_pct": 0.05}])
        result = evaluate_daily_alerts(df)
        assert result.iloc[0]["supply_alert"] == AlertLevel.UNKNOWN
        assert result.iloc[0]["price_alert"] == AlertLevel.GREEN


# === 最新預警摘要測試 ===

class TestGetLatestAlertStatus:
    """get_latest_alert_status 測試。"""

    def test_latest_alert_empty_df(self):
        """空 DataFrame 應回傳 UNKNOWN 與 '無可用資料'。"""
        result = get_latest_alert_status(pd.DataFrame())
        assert result["overall_alert"] == AlertLevel.UNKNOWN
        assert result["date"] is None
        assert result["message"] == "無可用資料"

    def test_latest_alert_normal(self):
        """正常資料應正確取最後一筆。"""
        df = pd.DataFrame([
            {
                "date": "2026-03-01",
                "supply_index": 0.9,
                "price_drop_pct": 0.05,
                "area_growth_pct": 0.05,
            },
            {
                "date": "2026-03-02",
                "supply_index": 1.15,
                "price_drop_pct": 0.08,
                "area_growth_pct": 0.03,
            },
        ])
        df = evaluate_daily_alerts(df)
        result = get_latest_alert_status(df)
        assert result["date"] == "2026-03-02"
        assert result["overall_alert"] == AlertLevel.YELLOW
        assert result["indicators"]["supply_index"]["alert"] == AlertLevel.YELLOW


# === 預警訊息格式測試 ===

class TestFormatAlertMessage:
    """format_alert_message 格式化測試。"""

    def test_format_alert_message(self):
        """訊息應包含日期、燈號、各指標值。"""
        alert_status = {
            "date": "2026-03-01",
            "overall_alert": AlertLevel.GREEN,
            "indicators": {
                "supply_index": {"value": 1.05, "alert": AlertLevel.GREEN, "label": "正常"},
                "price_drop_pct": {"value": 0.08, "alert": AlertLevel.GREEN, "label": "正常"},
                "area_growth_pct": {"value": None, "alert": AlertLevel.UNKNOWN, "label": "資料不足"},
            },
        }
        msg = format_alert_message(alert_status)
        assert "2026-03-01" in msg
        assert "正常" in msg
        assert "供給指數" in msg
        assert "1.05" in msg
        assert "8.0%" in msg
        assert "N/A" in msg

    def test_format_all_nan(self):
        """全部 N/A 時不應發生錯誤。"""
        alert_status = {
            "date": "2026-03-01",
            "overall_alert": AlertLevel.UNKNOWN,
            "indicators": {
                name: {"value": None, "alert": AlertLevel.UNKNOWN, "label": "資料不足"}
                for name in INDICATOR_NAMES
            },
        }
        msg = format_alert_message(alert_status)
        assert msg.count("N/A") == 3
