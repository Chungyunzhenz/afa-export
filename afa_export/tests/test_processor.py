"""
=============================================================================
 模組名稱：test_processor
 檔案說明：data_processor 模組的單元測試，涵蓋日期正規化、每日聚合、
           農情調查處理、時間序列建構、特徵工程（滯後/滾動/季節/價格變動）、
           預警指標計算、Prophet/XGBoost 資料集準備、全管線整合與資料儲存。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

import numpy as np
import pandas as pd
import pytest

from src.data_processor import (
    normalize_transaction_dates,
    normalize_tap_dates,
    aggregate_daily_transactions,
    aggregate_daily_tap,
    process_town_crop,
    build_daily_time_series,
    add_lag_features,
    add_rolling_features,
    add_seasonal_features,
    add_price_change_features,
    engineer_features,
    compute_alert_metrics,
    prepare_prophet_dataset,
    prepare_xgboost_dataset,
    process_all,
    save_processed_data,
    load_latest_raw_data,
)


# ============================================================
# Fixtures（測試用假資料）
# ============================================================

@pytest.fixture
def sample_transactions():
    """兩天、兩市場、兩品種的交易行情資料。"""
    return pd.DataFrame({
        "交易日期": ["2025-01-02", "2025-01-02", "2025-01-02", "2025-01-03"],
        "作物名稱": ["甘藍-初秋", "甘藍-改良種", "甘藍-初秋", "甘藍-初秋"],
        "市場名稱": ["台北一", "台北一", "台北二", "台北一"],
        "上價": [25.0, 30.0, 20.0, 28.0],
        "中價": [20.0, 25.0, 15.0, 22.0],
        "下價": [15.0, 20.0, 10.0, 18.0],
        "平均價": [20.0, 25.0, 15.0, 22.0],
        "交易量": [5000.0, 1000.0, 3000.0, 6000.0],
    })


@pytest.fixture
def sample_tap():
    """兩天的產銷履歷資料。"""
    return pd.DataFrame({
        "交易日期": ["20250102", "20250102", "20250103"],
        "作物名稱": ["甘藍", "甘藍", "甘藍"],
        "市場名稱": ["台北一", "台北二", "台北一"],
        "交易金額_元": [100000.0, 50000.0, 120000.0],
        "交易量_公斤": [5000.0, 2500.0, 6000.0],
        "溯源代號": ["TAP-001", "TAP-002", "TAP-003"],
    })


@pytest.fixture
def sample_town_crop():
    """兩年度、兩期作的農情調查資料。"""
    return pd.DataFrame({
        "年度": [112, 112, 112, 113, 113, 113],
        "期作": ["1", "2", "全年", "1", "2", "全年"],
        "縣市": ["雲林縣"] * 6,
        "鄉鎮": ["西螺鎮"] * 6,
        "作物代碼": ["V01"] * 6,
        "作物": ["甘藍"] * 6,
        "種植面積(公頃)": [80.0, 70.0, 150.0, 90.0, 80.0, 170.0],
        "收穫面積(公頃)": [78.0, 68.0, 146.0, 88.0, 78.0, 166.0],
        "每公頃收穫量(公斤)": [35000.0] * 6,
        "收量(公斤)": [2730000.0, 2380000.0, 5110000.0, 3080000.0, 2730000.0, 5810000.0],
    })


@pytest.fixture
def sample_daily_ts():
    """10 天的每日時間序列（含非交易日）。"""
    dates = pd.date_range("2025-01-01", periods=10, freq="D")
    return pd.DataFrame({
        "date": dates,
        "avg_price": [20.0, 21.0, 22.0, 19.0, 20.5, 21.5, 23.0, 18.0, 19.5, 20.0],
        "total_volume": [5000, 6000, 0, 5500, 7000, 0, 6500, 4000, 0, 5000],
        "high_price": [25.0, 26.0, 22.0, 24.0, 25.5, 21.5, 28.0, 23.0, 19.5, 25.0],
        "mid_price": [20.0, 21.0, 22.0, 19.0, 20.5, 21.5, 23.0, 18.0, 19.5, 20.0],
        "low_price": [15.0, 16.0, 22.0, 14.0, 15.5, 21.5, 18.0, 13.0, 19.5, 15.0],
        "is_trading_day": [False, True, True, False, True, True, False, True, True, False],
    })


# ============================================================
# 日期標準化測試
# ============================================================

class TestNormalizeDates:
    """交易行情與產銷履歷的日期標準化測試。"""

    def test_transaction_dates_basic(self, sample_transactions):
        """基本日期轉換為 datetime64。"""
        result = normalize_transaction_dates(sample_transactions)
        assert result["交易日期"].dtype == "datetime64[ns]"
        assert len(result) == 4

    def test_transaction_dates_invalid(self):
        """無效日期應被移除。"""
        df = pd.DataFrame({
            "交易日期": ["2025-01-02", "invalid-date", "2025-01-03"],
            "平均價": [20.0, 25.0, 22.0],
        })
        result = normalize_transaction_dates(df)
        assert len(result) == 2
        assert result["交易日期"].isna().sum() == 0

    def test_transaction_dates_empty(self):
        """空輸入回傳空 DataFrame。"""
        result = normalize_transaction_dates(pd.DataFrame())
        assert result.empty

    def test_tap_dates_basic(self, sample_tap):
        """產銷履歷日期格式（YYYYMMDD）轉換。"""
        result = normalize_tap_dates(sample_tap)
        assert result["交易日期"].dtype == "datetime64[ns]"
        assert len(result) == 3

    def test_tap_dates_invalid(self):
        """無效日期應被移除。"""
        df = pd.DataFrame({
            "交易日期": ["20250102", "baddate", "20250103"],
            "交易量_公斤": [5000.0, 3000.0, 6000.0],
        })
        result = normalize_tap_dates(df)
        assert len(result) == 2

    def test_tap_dates_empty(self):
        """空輸入回傳空 DataFrame。"""
        result = normalize_tap_dates(pd.DataFrame())
        assert result.empty


# ============================================================
# 交易行情每日聚合測試
# ============================================================

class TestAggregateDailyTransactions:
    """交易行情每日聚合邏輯測試。"""

    def test_weighted_average(self, sample_transactions):
        """加權平均價格正確性。"""
        df = normalize_transaction_dates(sample_transactions)
        result = aggregate_daily_transactions(df)

        day1 = result[result["date"] == pd.Timestamp("2025-01-02")].iloc[0]
        # 加權均價 = (20*5000 + 25*1000 + 15*3000) / 9000
        expected_avg = (20 * 5000 + 25 * 1000 + 15 * 3000) / 9000
        assert abs(day1["avg_price"] - expected_avg) < 0.01

    def test_total_volume(self, sample_transactions):
        """每日總交易量加總。"""
        df = normalize_transaction_dates(sample_transactions)
        result = aggregate_daily_transactions(df)

        day1 = result[result["date"] == pd.Timestamp("2025-01-02")].iloc[0]
        assert day1["total_volume"] == 9000.0

    def test_high_low_price(self, sample_transactions):
        """上價取 max，下價取 min。"""
        df = normalize_transaction_dates(sample_transactions)
        result = aggregate_daily_transactions(df)

        day1 = result[result["date"] == pd.Timestamp("2025-01-02")].iloc[0]
        assert day1["high_price"] == 30.0  # max of 25, 30, 20
        assert day1["low_price"] == 10.0   # min of 15, 20, 10

    def test_market_variety_count(self, sample_transactions):
        """市場數與品種數正確計算。"""
        df = normalize_transaction_dates(sample_transactions)
        result = aggregate_daily_transactions(df)

        day1 = result[result["date"] == pd.Timestamp("2025-01-02")].iloc[0]
        assert day1["market_count"] == 2    # 台北一, 台北二
        assert day1["variety_count"] == 2   # 甘藍-初秋, 甘藍-改良種

    def test_multi_day(self, sample_transactions):
        """兩天資料應產生兩列。"""
        df = normalize_transaction_dates(sample_transactions)
        result = aggregate_daily_transactions(df)
        assert len(result) == 2

    def test_zero_volume_excluded(self):
        """交易量為 0 的列應排除於加權計算之外。"""
        df = pd.DataFrame({
            "交易日期": pd.to_datetime(["2025-01-02", "2025-01-02"]),
            "作物名稱": ["甘藍-初秋", "甘藍-改良種"],
            "市場名稱": ["台北一", "台北一"],
            "上價": [25.0, 30.0],
            "中價": [20.0, 25.0],
            "下價": [15.0, 20.0],
            "平均價": [20.0, 25.0],
            "交易量": [5000.0, 0.0],
        })
        result = aggregate_daily_transactions(df)
        assert result.iloc[0]["total_volume"] == 5000.0
        assert result.iloc[0]["avg_price"] == 20.0

    def test_empty_input(self):
        """空輸入應回傳含 date 欄位的空 DataFrame。"""
        result = aggregate_daily_transactions(pd.DataFrame())
        assert result.empty
        assert "date" in result.columns


# ============================================================
# 產銷履歷每日聚合測試
# ============================================================

class TestAggregateDailyTap:
    """產銷履歷每日聚合邏輯測試。"""

    def test_basic_aggregation(self, sample_tap):
        """基本聚合：量、金額、筆數。"""
        df = normalize_tap_dates(sample_tap)
        result = aggregate_daily_tap(df)

        assert len(result) == 2
        day1 = result[result["date"] == pd.Timestamp("2025-01-02")].iloc[0]
        assert day1["tap_volume"] == 7500.0
        assert day1["tap_amount"] == 150000.0
        assert day1["tap_record_count"] == 2

    def test_avg_price_calculation(self, sample_tap):
        """隱含均價 = 金額 / 量。"""
        df = normalize_tap_dates(sample_tap)
        result = aggregate_daily_tap(df)

        day1 = result[result["date"] == pd.Timestamp("2025-01-02")].iloc[0]
        assert abs(day1["tap_avg_price"] - 150000.0 / 7500.0) < 0.01

    def test_empty_input(self):
        """空輸入應回傳含 date 欄位的空 DataFrame。"""
        result = aggregate_daily_tap(pd.DataFrame())
        assert result.empty
        assert "date" in result.columns


# ============================================================
# 農情調查處理測試
# ============================================================

class TestProcessTownCrop:
    """農情調查資料處理測試。"""

    def test_crop_filter_and_full_year(self, sample_town_crop):
        """應只取「全年」期作資料。"""
        result = process_town_crop(sample_town_crop, crop_name="甘藍")
        assert len(result) == 2

    def test_roc_to_western_year(self, sample_town_crop):
        """民國年應轉為西元年。"""
        result = process_town_crop(sample_town_crop, crop_name="甘藍")
        assert 2023 in result["year"].values  # 112 + 1911
        assert 2024 in result["year"].values  # 113 + 1911

    def test_national_aggregation(self):
        """多鄉鎮應加總為全國數據。"""
        df = pd.DataFrame({
            "年度": [112, 112],
            "期作": ["全年", "全年"],
            "縣市": ["雲林縣", "彰化縣"],
            "鄉鎮": ["西螺鎮", "溪湖鎮"],
            "作物代碼": ["V01", "V01"],
            "作物": ["甘藍", "甘藍"],
            "種植面積(公頃)": [150.0, 100.0],
            "收穫面積(公頃)": [146.0, 98.0],
            "每公頃收穫量(公斤)": [35000.0, 34000.0],
            "收量(公斤)": [5110000.0, 3332000.0],
        })
        result = process_town_crop(df)
        assert len(result) == 1
        assert result.iloc[0]["total_planted_area"] == 250.0
        assert result.iloc[0]["total_production"] == 8442000.0

    def test_prefix_match(self):
        """前綴匹配應正確篩選作物。"""
        df = pd.DataFrame({
            "年度": [112, 112],
            "期作": ["全年", "全年"],
            "縣市": ["雲林縣", "雲林縣"],
            "鄉鎮": ["西螺鎮", "西螺鎮"],
            "作物代碼": ["V01", "R01"],
            "作物": ["甘藍", "蘿蔔"],
            "種植面積(公頃)": [150.0, 200.0],
            "收穫面積(公頃)": [146.0, 195.0],
            "每公頃收穫量(公斤)": [35000.0, 30000.0],
            "收量(公斤)": [5110000.0, 5850000.0],
        })
        result = process_town_crop(df, crop_name="甘藍")
        assert len(result) == 1
        assert result.iloc[0]["total_planted_area"] == 150.0

    def test_empty_input(self):
        """空輸入應回傳含 year 欄位的空 DataFrame。"""
        result = process_town_crop(pd.DataFrame())
        assert result.empty
        assert "year" in result.columns


# ============================================================
# 每日時間序列合併測試
# ============================================================

class TestBuildDailyTimeSeries:
    """每日時間序列建構測試。"""

    def test_continuous_dates(self):
        """應產生連續日期（含非交易日）。"""
        trans = pd.DataFrame({
            "date": pd.to_datetime(["2025-01-02", "2025-01-04"]),
            "avg_price": [20.0, 22.0],
            "total_volume": [5000.0, 6000.0],
            "high_price": [25.0, 27.0],
            "mid_price": [20.0, 22.0],
            "low_price": [15.0, 17.0],
            "market_count": [2, 3],
            "variety_count": [2, 2],
        })
        tap = pd.DataFrame(columns=["date", "tap_volume", "tap_amount", "tap_avg_price", "tap_record_count"])
        tc = pd.DataFrame(columns=["year", "total_planted_area", "total_harvest_area", "total_production", "avg_yield_per_hectare"])

        result = build_daily_time_series(trans, tap, tc)
        # 01-02, 01-03, 01-04 = 3 天
        assert len(result) == 3
        assert result["date"].is_monotonic_increasing

    def test_non_trading_day_fill(self):
        """非交易日價格 ffill，量填 0。"""
        trans = pd.DataFrame({
            "date": pd.to_datetime(["2025-01-02", "2025-01-04"]),
            "avg_price": [20.0, 22.0],
            "total_volume": [5000.0, 6000.0],
            "high_price": [25.0, 27.0],
            "mid_price": [20.0, 22.0],
            "low_price": [15.0, 17.0],
            "market_count": [2, 3],
            "variety_count": [2, 2],
        })
        tap = pd.DataFrame(columns=["date", "tap_volume", "tap_amount", "tap_avg_price", "tap_record_count"])
        tc = pd.DataFrame(columns=["year", "total_planted_area", "total_harvest_area", "total_production", "avg_yield_per_hectare"])

        result = build_daily_time_series(trans, tap, tc)

        # 01-03（非交易日）
        day_03 = result[result["date"] == pd.Timestamp("2025-01-03")].iloc[0]
        assert day_03["avg_price"] == 20.0      # 從 01-02 前向填充
        assert day_03["total_volume"] == 0.0     # 填 0

    def test_is_trading_day(self):
        """is_trading_day 標記應正確。"""
        trans = pd.DataFrame({
            "date": pd.to_datetime(["2025-01-02", "2025-01-04"]),
            "avg_price": [20.0, 22.0],
            "total_volume": [5000.0, 6000.0],
            "high_price": [25.0, 27.0],
            "mid_price": [20.0, 22.0],
            "low_price": [15.0, 17.0],
            "market_count": [2, 3],
            "variety_count": [2, 2],
        })
        tap = pd.DataFrame(columns=["date", "tap_volume", "tap_amount", "tap_avg_price", "tap_record_count"])
        tc = pd.DataFrame(columns=["year", "total_planted_area", "total_harvest_area", "total_production", "avg_yield_per_hectare"])

        result = build_daily_time_series(trans, tap, tc)

        assert result.loc[result["date"] == pd.Timestamp("2025-01-02"), "is_trading_day"].iloc[0] == True
        assert result.loc[result["date"] == pd.Timestamp("2025-01-03"), "is_trading_day"].iloc[0] == False

    def test_town_crop_broadcast(self):
        """town_crop 年度資料應廣播到每一天。"""
        trans = pd.DataFrame({
            "date": pd.to_datetime(["2025-01-02", "2025-01-03"]),
            "avg_price": [20.0, 22.0],
            "total_volume": [5000.0, 6000.0],
            "high_price": [25.0, 27.0],
            "mid_price": [20.0, 22.0],
            "low_price": [15.0, 17.0],
            "market_count": [2, 3],
            "variety_count": [2, 2],
        })
        tap = pd.DataFrame(columns=["date", "tap_volume", "tap_amount", "tap_avg_price", "tap_record_count"])
        tc = pd.DataFrame({
            "year": [2025],
            "total_planted_area": [1000.0],
            "total_harvest_area": [980.0],
            "total_production": [34000000.0],
            "avg_yield_per_hectare": [34693.9],
        })

        result = build_daily_time_series(trans, tap, tc)
        assert result.iloc[0]["total_planted_area"] == 1000.0
        assert result.iloc[1]["total_planted_area"] == 1000.0

    def test_empty_all(self):
        """全部為空時回傳空 DataFrame。"""
        result = build_daily_time_series(
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
        )
        assert result.empty


# ============================================================
# 滯後特徵測試
# ============================================================

class TestLagFeatures:
    """滯後特徵（lag features）產生邏輯測試。"""

    def test_column_names(self, sample_daily_ts):
        """應產生正確命名的滯後欄位。"""
        result = add_lag_features(sample_daily_ts, "avg_price", lags=[1, 7])
        assert "avg_price_lag_1" in result.columns
        assert "avg_price_lag_7" in result.columns

    def test_values(self, sample_daily_ts):
        """lag_1 值應等於前一天的原始值。"""
        result = add_lag_features(sample_daily_ts, "avg_price", lags=[1])
        assert result.iloc[1]["avg_price_lag_1"] == 20.0

    def test_short_series_nan(self):
        """序列比滯後天數短時應產生 NaN。"""
        df = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=3),
            "avg_price": [20.0, 21.0, 22.0],
        })
        result = add_lag_features(df, "avg_price", lags=[5])
        assert result["avg_price_lag_5"].isna().all()

    def test_default_lags(self, sample_daily_ts):
        """預設滯後天數應包含 1, 2, 3, 7, 14, 30。"""
        result = add_lag_features(sample_daily_ts, "avg_price")
        for lag in [1, 2, 3, 7, 14, 30]:
            assert f"avg_price_lag_{lag}" in result.columns


# ============================================================
# 滾動統計特徵測試
# ============================================================

class TestRollingFeatures:
    """滾動統計特徵（rolling features）測試。"""

    def test_column_names(self, sample_daily_ts):
        """應產生 mean 與 std 兩類欄位。"""
        result = add_rolling_features(sample_daily_ts, "avg_price", windows=[7])
        assert "avg_price_rolling_mean_7" in result.columns
        assert "avg_price_rolling_std_7" in result.columns

    def test_min_periods(self):
        """min_periods=1 應使前幾筆不為 NaN。"""
        df = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=3),
            "avg_price": [20.0, 21.0, 22.0],
        })
        result = add_rolling_features(df, "avg_price", windows=[7])
        assert not np.isnan(result.iloc[0]["avg_price_rolling_mean_7"])

    def test_mean_correctness(self):
        """滾動平均計算正確性。"""
        df = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=3),
            "avg_price": [10.0, 20.0, 30.0],
        })
        result = add_rolling_features(df, "avg_price", windows=[3])
        assert abs(result.iloc[2]["avg_price_rolling_mean_3"] - 20.0) < 0.01


# ============================================================
# 季節性特徵測試
# ============================================================

class TestSeasonalFeatures:
    """季節性特徵產生邏輯測試。"""

    def test_day_of_week(self):
        """星期幾與週一旗標。"""
        df = pd.DataFrame({
            "date": pd.to_datetime(["2025-01-06"]),  # 星期一
        })
        result = add_seasonal_features(df)
        assert result.iloc[0]["day_of_week"] == 0
        assert result.iloc[0]["is_monday"] == 1

    def test_month_quarter(self):
        """月份與季度。"""
        df = pd.DataFrame({
            "date": pd.to_datetime(["2025-03-15"]),
        })
        result = add_seasonal_features(df)
        assert result.iloc[0]["month"] == 3
        assert result.iloc[0]["quarter"] == 1

    def test_cyclic_encoding_range(self, sample_daily_ts):
        """sin/cos 週期編碼值應在 [-1, 1] 範圍內。"""
        result = add_seasonal_features(sample_daily_ts)
        for col in ["sin_month", "cos_month", "sin_day_of_year", "cos_day_of_year"]:
            assert result[col].min() >= -1.0
            assert result[col].max() <= 1.0

    def test_all_columns_present(self, sample_daily_ts):
        """應產生所有預期的季節性欄位。"""
        result = add_seasonal_features(sample_daily_ts)
        expected = [
            "day_of_week", "month", "quarter", "week_of_year",
            "day_of_year", "is_monday", "sin_month", "cos_month",
            "sin_day_of_year", "cos_day_of_year",
        ]
        for col in expected:
            assert col in result.columns


# ============================================================
# 價格變動特徵測試
# ============================================================

class TestPriceChangeFeatures:
    """價格變動率與衍生指標測試。"""

    def test_pct_change(self):
        """日價格變動率計算正確性。"""
        df = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=3),
            "avg_price": [20.0, 22.0, 20.0],
            "total_volume": [5000.0, 6000.0, 5000.0],
        })
        result = add_price_change_features(df)
        # day 1 -> day 2: (22-20)/20 = 0.1
        assert abs(result.iloc[1]["price_pct_change_1d"] - 0.1) < 0.001

    def test_volatility_column(self, sample_daily_ts):
        """應產生 7 日價格波動率欄位。"""
        result = add_price_change_features(sample_daily_ts)
        assert "price_volatility_7d" in result.columns

    def test_volume_price_ratio(self):
        """量價比 = 交易量 / 均價。"""
        df = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=2),
            "avg_price": [20.0, 25.0],
            "total_volume": [10000.0, 12500.0],
        })
        result = add_price_change_features(df)
        assert abs(result.iloc[0]["volume_price_ratio"] - 500.0) < 0.01
        assert abs(result.iloc[1]["volume_price_ratio"] - 500.0) < 0.01


# ============================================================
# 統一特徵工程入口測試
# ============================================================

class TestEngineerFeatures:
    """engineer_features 整合入口測試。"""

    def test_all_feature_groups_present(self, sample_daily_ts):
        """應包含所有類型的衍生特徵。"""
        result = engineer_features(sample_daily_ts)

        # 滯後特徵
        assert "avg_price_lag_1" in result.columns
        assert "total_volume_lag_7" in result.columns

        # 滾動特徵
        assert "avg_price_rolling_mean_7" in result.columns
        assert "total_volume_rolling_std_14" in result.columns

        # 季節性特徵
        assert "day_of_week" in result.columns
        assert "sin_month" in result.columns

        # 價格變動特徵
        assert "price_pct_change_1d" in result.columns
        assert "volume_price_ratio" in result.columns

    def test_no_data_loss(self, sample_daily_ts):
        """特徵工程不應減少列數。"""
        result = engineer_features(sample_daily_ts)
        assert len(result) == len(sample_daily_ts)


# ============================================================
# 預警指標測試
# ============================================================

class TestAlertMetrics:
    """預警指標計算測試。"""

    def test_supply_index(self):
        """供給指數欄位應存在。"""
        daily = pd.DataFrame({
            "date": pd.to_datetime(["2024-06-01", "2025-06-01"]),
            "avg_price": [20.0, 22.0],
        })
        tc = pd.DataFrame({
            "year": [2024, 2025],
            "total_planted_area": [1000.0, 1200.0],
            "total_harvest_area": [980.0, 1176.0],
            "total_production": [34000000.0, 40800000.0],
            "avg_yield_per_hectare": [34693.9, 34693.9],
        })
        result = compute_alert_metrics(daily, tc)
        assert "supply_index" in result.columns

    def test_price_drop_pct(self, sample_daily_ts):
        """價格跌幅應 >= 0。"""
        tc = pd.DataFrame(columns=["year", "total_planted_area", "total_harvest_area", "total_production", "avg_yield_per_hectare"])
        result = compute_alert_metrics(sample_daily_ts, tc)
        assert "price_drop_pct" in result.columns
        non_null = result["price_drop_pct"].dropna()
        assert (non_null >= 0).all()

    def test_area_growth_pct(self):
        """面積成長率計算正確性。"""
        daily = pd.DataFrame({
            "date": pd.to_datetime(["2024-06-01", "2025-06-01"]),
            "avg_price": [20.0, 22.0],
        })
        tc = pd.DataFrame({
            "year": [2024, 2025],
            "total_planted_area": [1000.0, 1200.0],
            "total_harvest_area": [980.0, 1176.0],
            "total_production": [34000000.0, 40800000.0],
            "avg_yield_per_hectare": [34693.9, 34693.9],
        })
        result = compute_alert_metrics(daily, tc)
        assert "area_growth_pct" in result.columns
        # 2025 面積成長 = (1200-1000)/1000 = 0.2
        row_2025 = result[result["date"] == pd.Timestamp("2025-06-01")].iloc[0]
        assert abs(row_2025["area_growth_pct"] - 0.2) < 0.01

    def test_empty_town_crop(self, sample_daily_ts):
        """town_crop 為空時不應發生錯誤。"""
        result = compute_alert_metrics(sample_daily_ts, pd.DataFrame())
        assert "price_drop_pct" in result.columns


# ============================================================
# 模型資料集準備測試
# ============================================================

class TestPrepareDatasets:
    """Prophet 與 XGBoost 資料集準備測試。"""

    def test_prophet_ds_y(self, sample_daily_ts):
        """Prophet 資料集應含 ds 與 y 欄位。"""
        result = prepare_prophet_dataset(sample_daily_ts)
        assert "ds" in result.columns
        assert "y" in result.columns
        assert len(result) == len(sample_daily_ts)

    def test_prophet_empty(self):
        """空輸入應回傳含 ds 欄位的空 DataFrame。"""
        result = prepare_prophet_dataset(pd.DataFrame())
        assert result.empty
        assert "ds" in result.columns

    def test_prophet_regressors(self, sample_daily_ts):
        """有對應欄位時應自動加入 regressors。"""
        df = sample_daily_ts.copy()
        df["is_monday"] = 0
        df["sin_month"] = 0.5
        result = prepare_prophet_dataset(df)
        assert "is_monday" in result.columns
        assert "sin_month" in result.columns

    def test_xgboost_no_date(self, sample_daily_ts):
        """XGBoost 的 X 不應包含 date 欄位。"""
        X, y = prepare_xgboost_dataset(sample_daily_ts)
        assert "date" not in X.columns
        assert "is_trading_day" not in X.columns

    def test_xgboost_no_nan(self, sample_daily_ts):
        """XGBoost 資料集不應有 NaN。"""
        df = engineer_features(sample_daily_ts)
        X, y = prepare_xgboost_dataset(df)
        assert not X.isna().any().any()
        assert not y.isna().any()

    def test_xgboost_empty(self):
        """空輸入應回傳空結果。"""
        X, y = prepare_xgboost_dataset(pd.DataFrame())
        assert X.empty
        assert len(y) == 0


# ============================================================
# 全管線整合測試
# ============================================================

class TestProcessAll:
    """process_all 完整管線測試。"""

    def test_returns_all_keys(self, sample_transactions, sample_tap, sample_town_crop):
        """應回傳所有預期的 key。"""
        raw = {
            "transactions": sample_transactions,
            "tap": sample_tap,
            "town_crop": sample_town_crop,
        }
        result = process_all(raw, crop_name="甘藍")

        expected_keys = {
            "daily", "prophet_price", "prophet_volume",
            "xgboost_price", "xgboost_volume", "town_crop_annual",
        }
        assert set(result.keys()) == expected_keys

    def test_daily_not_empty(self, sample_transactions, sample_tap, sample_town_crop):
        """daily 結果不應為空。"""
        raw = {
            "transactions": sample_transactions,
            "tap": sample_tap,
            "town_crop": sample_town_crop,
        }
        result = process_all(raw, crop_name="甘藍")
        assert not result["daily"].empty

    def test_empty_input_graceful(self):
        """全空輸入不應發生錯誤。"""
        raw = {
            "transactions": pd.DataFrame(),
            "tap": pd.DataFrame(),
            "town_crop": pd.DataFrame(),
        }
        result = process_all(raw)
        assert result["daily"].empty
        assert result["prophet_price"].empty


# ============================================================
# 資料儲存測試
# ============================================================

class TestSaveProcessedData:
    """processed 資料儲存測試。"""

    def test_csv_files_created(self, tmp_path, monkeypatch):
        """應依據資料類型產生對應的 CSV 檔案。"""
        import config as cfg
        monkeypatch.setattr(cfg, "PROCESSED_DATA_DIR", tmp_path)

        processed = {
            "daily": pd.DataFrame({"a": [1, 2, 3]}),
            "prophet_price": pd.DataFrame({"ds": [1], "y": [2]}),
            "xgboost_price": (
                pd.DataFrame({"f1": [1, 2], "f2": [3, 4]}),
                pd.Series([10, 20]),
            ),
            "empty_df": pd.DataFrame(),
        }

        save_processed_data(processed, crop_name="甘藍")

        files = list(tmp_path.glob("*.csv"))
        filenames = [f.name for f in files]

        # daily + prophet_price + xgboost_X + xgboost_y = 4 檔
        assert len(files) == 4
        assert any("daily" in f for f in filenames)
        assert any("prophet_price" in f for f in filenames)
        assert any("xgboost_price_X" in f for f in filenames)
        assert any("xgboost_price_y" in f for f in filenames)


# ============================================================
# 原始資料讀取測試
# ============================================================

class TestLoadLatestRawData:
    """load_latest_raw_data 測試。"""

    def test_loads_latest_files(self, tmp_path, monkeypatch):
        """應讀取檔名排序最新的檔案。"""
        import config as cfg
        monkeypatch.setattr(cfg, "RAW_DATA_DIR", tmp_path)

        # 建立兩批檔案（舊和新）
        for source in ["transactions", "town_crop", "tap"]:
            pd.DataFrame({"old": [1]}).to_csv(
                tmp_path / f"{source}_甘藍_20250101_000000.csv", index=False,
            )
            pd.DataFrame({"new": [2, 3]}).to_csv(
                tmp_path / f"{source}_甘藍_20250102_000000.csv", index=False,
            )

        result = load_latest_raw_data("甘藍")

        assert "transactions" in result
        assert "town_crop" in result
        assert "tap" in result
        # 應讀取較新的檔案（20250102 > 20250101）
        assert len(result["transactions"]) == 2
        assert "new" in result["transactions"].columns

    def test_missing_source(self, tmp_path, monkeypatch):
        """缺少某資料來源時回傳空 DataFrame。"""
        import config as cfg
        monkeypatch.setattr(cfg, "RAW_DATA_DIR", tmp_path)

        # 只有 transactions 檔案
        pd.DataFrame({"a": [1]}).to_csv(
            tmp_path / "transactions_甘藍_20250101_000000.csv", index=False,
        )

        result = load_latest_raw_data("甘藍")

        assert not result["transactions"].empty
        assert result["town_crop"].empty
        assert result["tap"].empty
