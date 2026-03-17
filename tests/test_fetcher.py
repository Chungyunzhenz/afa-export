"""
=============================================================================
 模組名稱：test_fetcher
 檔案說明：data_fetcher 模組的單元測試，涵蓋日期轉換（民國↔西元）、
           OData 分頁請求、重試機制、各 API 抓取邏輯及資料儲存功能。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

from datetime import datetime
from unittest.mock import MagicMock, patch, call

import requests

import pandas as pd
import pytest

from src.data_fetcher import (
    _fetch_paginated,
    _roc_date_param,
    _to_western_date,
    fetch_farm_transactions,
    fetch_tap_data,
    fetch_town_crop,
    fetch_all_data,
    save_raw_data,
)


# ============================================================
# 日期轉換
# ============================================================

class TestToWesternDate:
    """民國年字串轉西元日期字串的測試。"""

    def test_standard(self):
        """標準三位數民國年轉換。"""
        assert _to_western_date("114.01.01") == "2025-01-01"

    def test_double_digit_year(self):
        """兩位數民國年轉換。"""
        assert _to_western_date("99.12.31") == "2010-12-31"

    def test_with_whitespace(self):
        """含前後空白的輸入應正確處理。"""
        assert _to_western_date("  113.06.15  ") == "2024-06-15"

    def test_year_100(self):
        """民國 100 年轉換。"""
        assert _to_western_date("100.01.01") == "2011-01-01"


class TestRocDateParam:
    """datetime / 字串轉民國年參數格式的測試。"""

    def test_from_datetime(self):
        """從 datetime 物件轉換。"""
        dt = datetime(2025, 3, 1)
        assert _roc_date_param(dt) == "114.03.01"

    def test_from_string(self):
        """從西元日期字串轉換。"""
        assert _roc_date_param("2026-02-28") == "115.02.28"

    def test_single_digit_month_day(self):
        """月、日為個位數時應補零。"""
        dt = datetime(2024, 1, 5)
        assert _roc_date_param(dt) == "113.01.05"


# ============================================================
# 分頁請求
# ============================================================

class TestFetchPaginated:
    """OData 分頁取得資料的測試。"""

    @patch("src.data_fetcher.time.sleep")
    @patch("src.data_fetcher.requests.get")
    def test_single_page(self, mock_get, mock_sleep):
        """回傳筆數 < page_size 時僅取一頁。"""
        mock_resp = MagicMock()
        mock_resp.json.return_value = [{"a": 1}, {"a": 2}]
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp

        result = _fetch_paginated("http://example.com", {"q": "test"}, page_size=1000)

        assert len(result) == 2
        assert result[0] == {"a": 1}
        mock_get.assert_called_once()

    @patch("src.data_fetcher.time.sleep")
    @patch("src.data_fetcher.requests.get")
    def test_multi_page(self, mock_get, mock_sleep):
        """多頁分頁合併。"""
        page1 = [{"id": i} for i in range(10)]
        page2 = [{"id": i} for i in range(10, 15)]

        mock_resp1 = MagicMock()
        mock_resp1.json.return_value = page1
        mock_resp1.raise_for_status.return_value = None

        mock_resp2 = MagicMock()
        mock_resp2.json.return_value = page2
        mock_resp2.raise_for_status.return_value = None

        mock_get.side_effect = [mock_resp1, mock_resp2]

        result = _fetch_paginated("http://example.com", {}, page_size=10)

        assert len(result) == 15
        assert mock_get.call_count == 2
        # 分頁之間應有 sleep 以避免頻率限制
        mock_sleep.assert_called()

    @patch("src.data_fetcher.time.sleep")
    @patch("src.data_fetcher.requests.get")
    def test_empty_response(self, mock_get, mock_sleep):
        """API 回傳空 list 時回傳空結果。"""
        mock_resp = MagicMock()
        mock_resp.json.return_value = []
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp

        result = _fetch_paginated("http://example.com", {})

        assert result == []

    @patch("src.data_fetcher.time.sleep")
    @patch("src.data_fetcher.requests.get")
    def test_retry_on_error(self, mock_get, mock_sleep):
        """HTTP 錯誤時應重試，第二次成功。"""
        mock_get.side_effect = [
            requests.RequestException("connection error"),
            MagicMock(
                json=MagicMock(return_value=[{"ok": True}]),
                raise_for_status=MagicMock(return_value=None),
            ),
        ]

        result = _fetch_paginated("http://example.com", {}, max_retries=3)

        assert len(result) == 1
        assert result[0] == {"ok": True}


# ============================================================
# FarmTransData（交易行情 API）
# ============================================================

class TestFetchFarmTransactions:
    """交易行情 API 抓取測試。"""

    @patch("src.data_fetcher._fetch_paginated")
    def test_basic_fetch(self, mock_paginated):
        """基本抓取流程：篩選作物、日期轉換、數值轉型。"""
        mock_paginated.return_value = [
            {
                "交易日期": "114.01.02",
                "作物名稱": "甘藍-初秋",
                "市場名稱": "台北一",
                "上價": "25.0",
                "中價": "20.0",
                "下價": "15.0",
                "平均價": "20.0",
                "交易量": "5000",
            },
            {
                "交易日期": "114.01.02",
                "作物名稱": "蘿蔔-白玉",
                "市場名稱": "台北一",
                "上價": "10.0",
                "中價": "8.0",
                "下價": "6.0",
                "平均價": "8.0",
                "交易量": "3000",
            },
        ]

        df = fetch_farm_transactions("甘藍", "2025-01-01", "2025-01-03")

        # 應篩選出甘藍，排除蘿蔔
        assert len(df) == 1
        assert df.iloc[0]["作物名稱"] == "甘藍-初秋"
        # 日期應轉為西元
        assert df.iloc[0]["交易日期"] == "2025-01-02"
        # 數值應為數字型別
        assert df.iloc[0]["平均價"] == 20.0
        assert df.iloc[0]["交易量"] == 5000.0

    @patch("src.data_fetcher._fetch_paginated")
    def test_empty_result(self, mock_paginated):
        """查無資料時回傳空 DataFrame。"""
        mock_paginated.return_value = []

        df = fetch_farm_transactions("甘藍", "2025-01-01", "2025-01-03")

        assert isinstance(df, pd.DataFrame)
        assert df.empty

    @patch("src.data_fetcher._fetch_paginated")
    def test_api_name_direct(self, mock_paginated):
        """直接使用 API 名稱（甘藍）也能運作。"""
        mock_paginated.return_value = [
            {
                "交易日期": "114.02.10",
                "作物名稱": "甘藍-改良種",
                "市場名稱": "台中",
                "上價": "30",
                "中價": "25",
                "下價": "20",
                "平均價": "25",
                "交易量": "8000",
            },
        ]

        df = fetch_farm_transactions("甘藍", "2025-02-01", "2025-02-15")

        assert len(df) == 1


# ============================================================
# TownCropData（農情調查 API）
# ============================================================

class TestFetchTownCrop:
    """農情調查 API 抓取測試。"""

    @patch("src.data_fetcher._fetch_paginated")
    def test_basic_fetch(self, mock_paginated):
        """基本抓取：數值轉型及 API 參數驗證。"""
        mock_paginated.return_value = [
            {
                "年度": "112",
                "期作": "1",
                "縣市": "雲林縣",
                "鄉鎮": "西螺鎮",
                "作物代碼": "V01",
                "作物": "甘藍",
                "種植面積(公頃)": "150.5",
                "收穫面積(公頃)": "148.0",
                "每公頃收穫量(公斤)": "35000",
                "收量(公斤)": "5180000",
            },
        ]

        df = fetch_town_crop("甘藍", 112)

        assert len(df) == 1
        assert df.iloc[0]["種植面積(公頃)"] == 150.5
        assert df.iloc[0]["收量(公斤)"] == 5180000.0

        # 驗證 API 呼叫參數
        mock_paginated.assert_called_once()
        call_args = mock_paginated.call_args
        assert call_args[0][1]["year"] == 112
        assert call_args[0][1]["作物"] == "甘藍"

    @patch("src.data_fetcher._fetch_paginated")
    def test_empty_result(self, mock_paginated):
        """查無資料時回傳空 DataFrame。"""
        mock_paginated.return_value = []

        df = fetch_town_crop("甘藍", 112)

        assert isinstance(df, pd.DataFrame)
        assert df.empty


# ============================================================
# TAPData（產銷履歷 API）
# ============================================================

class TestFetchTapData:
    """產銷履歷 API 抓取測試。"""

    @patch("src.data_fetcher._fetch_paginated")
    def test_basic_fetch(self, mock_paginated):
        """基本抓取：篩選作物、數值轉型。"""
        mock_paginated.return_value = [
            {
                "交易日期": "2025-01-02",
                "作物代號": "V01",
                "作物名稱": "甘藍",
                "市場名稱": "台北一",
                "交易金額_元": "100000",
                "交易量_公斤": "5000",
                "溯源代號": "TAP-001",
            },
            {
                "交易日期": "2025-01-02",
                "作物代號": "R01",
                "作物名稱": "蘿蔔",
                "市場名稱": "台北一",
                "交易金額_元": "50000",
                "交易量_公斤": "3000",
                "溯源代號": "TAP-002",
            },
        ]

        df = fetch_tap_data("甘藍", "2025-01-01", "2025-01-03")

        # 應篩選出甘藍
        assert len(df) == 1
        assert df.iloc[0]["作物名稱"] == "甘藍"
        # 日期維持西元格式（不轉換）
        assert df.iloc[0]["交易日期"] == "2025-01-02"
        # 數值轉型
        assert df.iloc[0]["交易金額_元"] == 100000.0

    @patch("src.data_fetcher._fetch_paginated")
    def test_datetime_input(self, mock_paginated):
        """接受 datetime 物件作為日期參數。"""
        mock_paginated.return_value = []

        df = fetch_tap_data("甘藍", datetime(2025, 1, 1), datetime(2025, 1, 3))

        assert df.empty
        # 驗證傳入的日期為西元格式
        call_args = mock_paginated.call_args
        assert call_args[0][1]["StartDate"] == "2025-01-01"
        assert call_args[0][1]["EndDate"] == "2025-01-03"


# ============================================================
# 整合函式
# ============================================================

class TestFetchAllData:
    """整合抓取函式測試。"""

    @patch("src.data_fetcher.fetch_tap_data")
    @patch("src.data_fetcher.fetch_town_crop")
    @patch("src.data_fetcher.fetch_farm_transactions")
    def test_returns_all_sources(self, mock_trans, mock_town, mock_tap):
        """應回傳三個資料來源的結果。"""
        mock_trans.return_value = pd.DataFrame({"col": [1]})
        mock_town.return_value = pd.DataFrame({"col": [2]})
        mock_tap.return_value = pd.DataFrame({"col": [3]})

        result = fetch_all_data("甘藍", "2025-01-01", "2025-12-31")

        assert "transactions" in result
        assert "town_crop" in result
        assert "tap" in result
        assert len(result["transactions"]) == 1
        assert len(result["tap"]) == 1

    @patch("src.data_fetcher.fetch_tap_data")
    @patch("src.data_fetcher.fetch_town_crop")
    @patch("src.data_fetcher.fetch_farm_transactions")
    def test_multi_year_town_crop(self, mock_trans, mock_town, mock_tap):
        """跨年度時應對每個民國年分別呼叫 fetch_town_crop。"""
        mock_trans.return_value = pd.DataFrame()
        mock_tap.return_value = pd.DataFrame()
        mock_town.return_value = pd.DataFrame({"col": [1]})

        result = fetch_all_data("甘藍", "2024-01-01", "2025-12-31")

        # 2024 → 民國 113, 2025 → 民國 114，應呼叫兩次
        assert mock_town.call_count == 2
        years_called = [c[0][1] for c in mock_town.call_args_list]
        assert 113 in years_called
        assert 114 in years_called


# ============================================================
# 儲存
# ============================================================

class TestSaveRawData:
    """原始資料儲存測試。"""

    @patch("src.data_fetcher.config")
    def test_save_creates_files(self, mock_config, tmp_path):
        """非空 DataFrame 應產生 CSV 檔案，空的應跳過。"""
        mock_config.RAW_DATA_DIR = tmp_path

        data = {
            "transactions": pd.DataFrame({"a": [1, 2]}),
            "town_crop": pd.DataFrame({"b": [3]}),
            "tap": pd.DataFrame(),  # 空的，應跳過
        }

        save_raw_data(data, "甘藍")

        csv_files = list(tmp_path.glob("*.csv"))
        assert len(csv_files) == 2

        filenames = [f.name for f in csv_files]
        assert any("transactions" in f for f in filenames)
        assert any("town_crop" in f for f in filenames)
        # 空的 tap 不應產生檔案
        assert not any("tap" in f for f in filenames)
