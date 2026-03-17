"""
=============================================================================
 模組名稱：generate_notebooks
 檔案說明：自動產生探索性資料分析（EDA）Jupyter Notebook，
           為甘藍與文心蘭各產生一本，內容涵蓋資料概覽、價格趨勢、交易量、
           季節性、供需農情、成本結構、相關性與建模前評估等章節。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

import json
import uuid
from pathlib import Path


def _cell_id() -> str:
    """產生唯一的 cell ID（取 UUID 前 8 碼）。

    Returns
    -------
    str
        8 字元的十六進位字串
    """
    return uuid.uuid4().hex[:8]


def md(source: str) -> dict:
    """
    建立 Markdown cell 字典。

    Parameters
    ----------
    source : str
        Markdown 原始文字

    Returns
    -------
    dict
        符合 nbformat 4 規格的 Markdown cell
    """
    return {
        "cell_type": "markdown",
        "id": _cell_id(),
        "metadata": {},
        "source": [line + "\n" for line in source.split("\n")],
    }


def code(source: str) -> dict:
    """
    建立 Code cell 字典。

    Parameters
    ----------
    source : str
        Python 程式碼原始文字

    Returns
    -------
    dict
        符合 nbformat 4 規格的 Code cell
    """
    return {
        "cell_type": "code",
        "id": _cell_id(),
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.split("\n")],
    }


def build_notebook(crop_display: str, crop_api: str) -> dict:
    """
    建立完整的 EDA notebook，包含 8 個章節的分析內容。

    Parameters
    ----------
    crop_display : str
        顯示名稱（如 "甘藍" 或 "文心蘭"）
    crop_api : str
        API/檔案名稱（如 "甘藍" 或 "文心蘭"）

    Returns
    -------
    dict
        符合 nbformat 4 規格的完整 notebook 字典
    """
    cells = []

    # ================================================================
    # 標題
    # ================================================================
    cells.append(md(f"# {crop_display}（{crop_api}）探索性資料分析 (EDA)\n\n分析期間：2015 ~ 2026"))

    # ================================================================
    # 第 1 章：資料載入與概覽
    # ================================================================
    cells.append(md("## 1. 資料載入與概覽"))

    cells.append(code(f"""\
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# 中文字型設定
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_style("whitegrid")

# 顏色
MAIN_COLOR = "#2196F3"
ACCENT_COLOR = "#FF9800"
ALERT_COLOR = "#F44336"

print("套件載入完成")"""))

    cells.append(code(f"""\
# 載入資料 — 自動搜尋最新的 processed 檔案
from pathlib import Path
import glob

DATA_DIR = Path("../data/processed/{crop_api}")
crop_api = "{crop_api}"

def find_latest(pattern):
    \"\"\"找到最新的檔案（依檔名時間戳排序）。\"\"\"
    files = sorted(DATA_DIR.glob(pattern), reverse=True)
    if files:
        return files[0]
    return None

daily_path = find_latest(f"daily_{{crop_api}}_*.csv")
cost_path = find_latest(f"cost_annual_{{crop_api}}_*.csv")
town_path = find_latest(f"town_crop_annual_{{crop_api}}_*.csv")

print(f"Daily:     {{daily_path}}")
print(f"Cost:      {{cost_path}}")
print(f"Town Crop: {{town_path}}")"""))

    cells.append(code(f"""\
# 讀取資料
daily = pd.read_csv(daily_path, parse_dates=["date"]) if daily_path else pd.DataFrame()
cost = pd.read_csv(cost_path) if cost_path else pd.DataFrame()
town = pd.read_csv(town_path) if town_path else pd.DataFrame()

print(f"=== {crop_display} Daily 時間序列 ===")
print(f"Shape: {{daily.shape}}")
print(f"日期範圍: {{daily['date'].min()}} ~ {{daily['date'].max()}}")
print(f"交易日數: {{daily['is_trading_day'].sum()}} / {{len(daily)}} 天")
print()
daily.info()"""))

    cells.append(code("""\
# 基本統計
daily.describe().round(2)"""))

    cells.append(code("""\
# 缺值統計
missing = daily.isnull().sum()
missing_pct = (missing / len(daily) * 100).round(1)
missing_df = pd.DataFrame({"缺值數": missing, "缺值率(%)": missing_pct})
missing_df = missing_df[missing_df["缺值數"] > 0].sort_values("缺值率(%)", ascending=False)
print(f"有缺值的欄位: {len(missing_df)} / {len(daily.columns)}")
missing_df"""))

    cells.append(code("""\
# 缺值熱力圖（取關鍵欄位）
key_cols = ["avg_price", "total_volume", "high_price", "mid_price", "low_price",
            "tap_volume", "tap_avg_price", "total_planted_area", "total_production",
            "cost_total", "cost_per_kg"]
key_cols = [c for c in key_cols if c in daily.columns]

fig, ax = plt.subplots(figsize=(14, 4))
sns.heatmap(daily[key_cols].isnull().T, cbar=False, cmap="YlOrRd", ax=ax)
ax.set_title("缺值分布熱力圖（黃色 = 有值，紅色 = 缺值）")
ax.set_xlabel("時間索引")
plt.tight_layout()
plt.show()"""))

    # ================================================================
    # 第 2 章：價格趨勢分析
    # ================================================================
    cells.append(md("## 2. 價格趨勢分析"))

    cells.append(code(f"""\
# 每日均價折線圖
trading = daily[daily["is_trading_day"]].copy()

fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(trading["date"], trading["avg_price"], linewidth=0.6, color=MAIN_COLOR, alpha=0.7)

# 30 日移動平均
if "avg_price_rolling_mean_30" in trading.columns:
    ax.plot(trading["date"], trading["avg_price_rolling_mean_30"],
            linewidth=1.5, color=ACCENT_COLOR, label="30 日移動平均")

ax.set_title("{crop_display} 每日均價走勢（2015-2026）", fontsize=14)
ax.set_ylabel("均價（元/公斤）")
ax.legend()
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout()
plt.show()"""))

    cells.append(code(f"""\
# 年度箱型圖
trading["year"] = trading["date"].dt.year

fig, ax = plt.subplots(figsize=(14, 5))
sns.boxplot(data=trading, x="year", y="avg_price", ax=ax,
            color=MAIN_COLOR, fliersize=2)
ax.set_title("{crop_display} 各年度價格分布", fontsize=14)
ax.set_xlabel("年度")
ax.set_ylabel("均價（元/公斤）")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()"""))

    cells.append(code(f"""\
# 上價/中價/下價 帶狀圖
fig, ax = plt.subplots(figsize=(16, 5))
ax.fill_between(trading["date"], trading["low_price"], trading["high_price"],
                alpha=0.2, color=MAIN_COLOR, label="下價-上價區間")
ax.plot(trading["date"], trading["mid_price"], linewidth=0.8, color=MAIN_COLOR, label="中價")
ax.set_title("{crop_display} 價格帶狀圖", fontsize=14)
ax.set_ylabel("價格（元/公斤）")
ax.legend()
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout()
plt.show()"""))

    cells.append(code(f"""\
# 價格分布 histogram + KDE
fig, ax = plt.subplots(figsize=(10, 5))
sns.histplot(trading["avg_price"].dropna(), kde=True, bins=60, color=MAIN_COLOR, ax=ax)
ax.axvline(trading["avg_price"].mean(), color=ALERT_COLOR, linestyle="--",
           label=f'平均: {{trading["avg_price"].mean():.1f}}')
ax.axvline(trading["avg_price"].median(), color=ACCENT_COLOR, linestyle="--",
           label=f'中位數: {{trading["avg_price"].median():.1f}}')
ax.set_title("{crop_display} 價格分布", fontsize=14)
ax.set_xlabel("均價（元/公斤）")
ax.legend()
plt.tight_layout()
plt.show()"""))

    # ================================================================
    # 第 3 章：交易量分析
    # ================================================================
    cells.append(md("## 3. 交易量分析"))

    cells.append(code(f"""\
# 每日交易量時間序列
fig, ax = plt.subplots(figsize=(16, 5))
ax.bar(trading["date"], trading["total_volume"], width=1.0, alpha=0.5, color=MAIN_COLOR)

if "total_volume_rolling_mean_30" in trading.columns:
    ax.plot(trading["date"], trading["total_volume_rolling_mean_30"],
            linewidth=1.5, color=ALERT_COLOR, label="30 日移動平均")

ax.set_title("{crop_display} 每日交易量", fontsize=14)
ax.set_ylabel("交易量（公斤）")
ax.legend()
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout()
plt.show()"""))

    cells.append(code(f"""\
# 交易量 vs 價格 散佈圖
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(trading["total_volume"], trading["avg_price"],
           alpha=0.15, s=5, color=MAIN_COLOR)
ax.set_title("{crop_display} 交易量 vs 價格", fontsize=14)
ax.set_xlabel("交易量（公斤）")
ax.set_ylabel("均價（元/公斤）")

# 相關係數
corr = trading[["total_volume", "avg_price"]].dropna().corr().iloc[0, 1]
ax.annotate(f"r = {{corr:.3f}}", xy=(0.05, 0.95), xycoords="axes fraction", fontsize=12)
plt.tight_layout()
plt.show()"""))

    cells.append(code(f"""\
# 市場數 & 品種數趨勢
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 6), sharex=True)

ax1.plot(trading["date"], trading["market_count"], linewidth=0.5, color=MAIN_COLOR)
ax1.set_title("{crop_display} 每日交易市場數", fontsize=12)
ax1.set_ylabel("市場數")

ax2.plot(trading["date"], trading["variety_count"], linewidth=0.5, color=ACCENT_COLOR)
ax2.set_title("{crop_display} 每日交易品種數", fontsize=12)
ax2.set_ylabel("品種數")
ax2.xaxis.set_major_locator(mdates.YearLocator())
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

plt.tight_layout()
plt.show()"""))

    # ================================================================
    # 第 4 章：季節性分析
    # ================================================================
    cells.append(md("## 4. 季節性分析"))

    cells.append(code(f"""\
# 月度均價箱型圖
trading["month"] = trading["date"].dt.month

fig, ax = plt.subplots(figsize=(12, 5))
sns.boxplot(data=trading, x="month", y="avg_price", ax=ax, color=MAIN_COLOR, fliersize=2)
ax.set_title("{crop_display} 月度價格分布", fontsize=14)
ax.set_xlabel("月份")
ax.set_ylabel("均價（元/公斤）")
ax.set_xticklabels([f"{{m}}月" for m in range(1, 13)])
plt.tight_layout()
plt.show()"""))

    cells.append(code(f"""\
# 週內效應
day_names = ["一", "二", "三", "四", "五", "六", "日"]
trading["dow"] = trading["date"].dt.dayofweek

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# 價格
dow_price = trading.groupby("dow")["avg_price"].agg(["mean", "std"])
ax1.bar(range(7), dow_price["mean"], yerr=dow_price["std"], color=MAIN_COLOR, alpha=0.7, capsize=3)
ax1.set_title("{crop_display} 各星期幾的平均價格", fontsize=12)
ax1.set_xticks(range(7))
ax1.set_xticklabels([f"週{{d}}" for d in day_names])
ax1.set_ylabel("均價（元/公斤）")

# 交易量
dow_vol = trading.groupby("dow")["total_volume"].agg(["mean", "std"])
ax2.bar(range(7), dow_vol["mean"], yerr=dow_vol["std"], color=ACCENT_COLOR, alpha=0.7, capsize=3)
ax2.set_title("{crop_display} 各星期幾的平均交易量", fontsize=12)
ax2.set_xticks(range(7))
ax2.set_xticklabels([f"週{{d}}" for d in day_names])
ax2.set_ylabel("交易量（公斤）")

plt.tight_layout()
plt.show()"""))

    cells.append(code(f"""\
# 年月均價 heatmap
monthly_avg = trading.groupby([trading["date"].dt.year, trading["date"].dt.month])["avg_price"].mean()
monthly_avg = monthly_avg.unstack(level=1)
monthly_avg.columns = [f"{{m}}月" for m in monthly_avg.columns]

fig, ax = plt.subplots(figsize=(14, 8))
sns.heatmap(monthly_avg, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax, linewidths=0.5)
ax.set_title("{crop_display} 年月均價 Heatmap", fontsize=14)
ax.set_ylabel("年度")
ax.set_xlabel("月份")
plt.tight_layout()
plt.show()"""))

    cells.append(code(f"""\
# Seasonal Decompose（使用交易日資料，週期 = 365）
price_series = daily.set_index("date")["avg_price"].dropna()

# 重新取樣為每日頻率，前向填補
price_daily = price_series.asfreq("D").ffill()

if len(price_daily) > 730:
    decomp = seasonal_decompose(price_daily, model="additive", period=365)

    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
    decomp.observed.plot(ax=axes[0], color=MAIN_COLOR, linewidth=0.5)
    axes[0].set_title("觀測值")
    axes[0].set_ylabel("元/公斤")

    decomp.trend.plot(ax=axes[1], color=ACCENT_COLOR, linewidth=1.2)
    axes[1].set_title("趨勢")
    axes[1].set_ylabel("元/公斤")

    decomp.seasonal.plot(ax=axes[2], color="green", linewidth=0.5)
    axes[2].set_title("季節性")
    axes[2].set_ylabel("元/公斤")

    decomp.resid.plot(ax=axes[3], color="gray", linewidth=0.5)
    axes[3].set_title("殘差")
    axes[3].set_ylabel("元/公斤")

    fig.suptitle(f"{crop_display} 時間序列分解（年週期）", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.show()
else:
    print("資料不足 2 年，無法進行季節性分解")"""))

    # ================================================================
    # 第 5 章：供需與農情分析
    # ================================================================
    cells.append(md("## 5. 供需與農情分析"))

    cells.append(code(f"""\
if not town.empty:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 種植面積
    axes[0, 0].bar(town["year"], town["total_planted_area"], color=MAIN_COLOR, alpha=0.7)
    axes[0, 0].set_title("年度種植面積", fontsize=12)
    axes[0, 0].set_ylabel("公頃")
    axes[0, 0].tick_params(axis="x", rotation=45)

    # 總產量
    axes[0, 1].bar(town["year"], town["total_production"] / 1e6, color=ACCENT_COLOR, alpha=0.7)
    axes[0, 1].set_title("年度總產量", fontsize=12)
    axes[0, 1].set_ylabel("百萬公斤")
    axes[0, 1].tick_params(axis="x", rotation=45)

    # 單位面積產量
    axes[1, 0].plot(town["year"], town["avg_yield_per_hectare"], marker="o", color=MAIN_COLOR)
    axes[1, 0].set_title("單位面積產量趨勢", fontsize=12)
    axes[1, 0].set_ylabel("公斤/公頃")
    axes[1, 0].tick_params(axis="x", rotation=45)

    # 供給指數（當年產量 / 近 5 年滾動均值）
    town_sorted = town.sort_values("year")
    rolling_5yr = town_sorted["total_production"].rolling(5, min_periods=1).mean()
    supply_idx = town_sorted["total_production"] / rolling_5yr

    axes[1, 1].bar(town_sorted["year"], supply_idx, color=MAIN_COLOR, alpha=0.7)
    axes[1, 1].axhline(y=1.1, color=ACCENT_COLOR, linestyle="--", label="注意（1.1）")
    axes[1, 1].axhline(y=1.2, color=ALERT_COLOR, linestyle="--", label="警戒（1.2）")
    axes[1, 1].set_title("供給指數（當年/5年均量）", fontsize=12)
    axes[1, 1].legend()
    axes[1, 1].tick_params(axis="x", rotation=45)

    fig.suptitle(f"{crop_display} 農情調查分析", fontsize=14)
    plt.tight_layout()
    plt.show()
else:
    print("無農情調查資料")"""))

    cells.append(code(f"""\
# 產量 vs 年均價 散佈圖
if not town.empty:
    annual_price = trading.groupby("year")["avg_price"].mean().reset_index()
    merged = town.merge(annual_price, on="year", how="inner")

    if not merged.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(merged["total_production"] / 1e6, merged["avg_price"],
                   s=80, color=MAIN_COLOR, edgecolors="white", linewidth=1.2)
        for _, row in merged.iterrows():
            ax.annotate(str(int(row["year"])),
                        (row["total_production"] / 1e6, row["avg_price"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=9)
        ax.set_title(f"{crop_display} 年度產量 vs 年均價", fontsize=14)
        ax.set_xlabel("總產量（百萬公斤）")
        ax.set_ylabel("年均價（元/公斤）")

        corr = merged[["total_production", "avg_price"]].corr().iloc[0, 1]
        ax.annotate(f"r = {{corr:.3f}}", xy=(0.05, 0.95), xycoords="axes fraction", fontsize=12)
        plt.tight_layout()
        plt.show()"""))

    # ================================================================
    # 第 6 章：生產成本分析
    # ================================================================
    cells.append(md("## 6. 生產成本分析"))

    cells.append(code(f"""\
if not cost.empty:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 成本堆疊面積圖
    cost_items = ["cost_seed", "cost_fertilizer", "cost_pesticide", "cost_labor", "cost_machine"]
    cost_labels = ["種苗費", "肥料費", "農藥費", "人工費", "機械費"]
    available = [(c, l) for c, l in zip(cost_items, cost_labels) if c in cost.columns and cost[c].notna().any()]

    if available:
        cols, labels = zip(*available)
        axes[0, 0].stackplot(cost["year"], *[cost[c].fillna(0) for c in cols],
                             labels=labels, alpha=0.8)
        axes[0, 0].set_title("生產成本結構", fontsize=12)
        axes[0, 0].set_ylabel("元/公頃")
        axes[0, 0].legend(loc="upper left", fontsize=8)
        axes[0, 0].tick_params(axis="x", rotation=45)

    # 每公斤成本 vs 年均價
    if "cost_per_kg" in cost.columns:
        annual_price = trading.groupby("year")["avg_price"].mean().reset_index()
        cost_price = cost.merge(annual_price, on="year", how="inner")

        if not cost_price.empty:
            axes[0, 1].plot(cost_price["year"], cost_price["cost_per_kg"],
                            marker="o", color=ALERT_COLOR, label="生產成本/kg")
            axes[0, 1].plot(cost_price["year"], cost_price["avg_price"],
                            marker="s", color=MAIN_COLOR, label="市場均價/kg")
            axes[0, 1].set_title("每公斤成本 vs 市場均價", fontsize=12)
            axes[0, 1].set_ylabel("元/公斤")
            axes[0, 1].legend()
            axes[0, 1].tick_params(axis="x", rotation=45)

    # 利潤趨勢
    if "profit" in cost.columns:
        colors = [MAIN_COLOR if p >= 0 else ALERT_COLOR for p in cost["profit"].fillna(0)]
        axes[1, 0].bar(cost["year"], cost["profit"].fillna(0), color=colors, alpha=0.7)
        axes[1, 0].axhline(y=0, color="black", linewidth=0.8)
        axes[1, 0].set_title("年度損益", fontsize=12)
        axes[1, 0].set_ylabel("元/公頃")
        axes[1, 0].tick_params(axis="x", rotation=45)

    # 成本結構佔比
    if available:
        cost_pct = cost[list(cols)].fillna(0)
        row_sum = cost_pct.sum(axis=1).replace(0, np.nan)
        cost_pct = cost_pct.div(row_sum, axis=0) * 100

        axes[1, 1].stackplot(cost["year"], *[cost_pct[c] for c in cols],
                             labels=labels, alpha=0.8)
        axes[1, 1].set_title("成本結構佔比變化", fontsize=12)
        axes[1, 1].set_ylabel("佔比（%）")
        axes[1, 1].set_ylim(0, 100)
        axes[1, 1].legend(loc="upper left", fontsize=8)
        axes[1, 1].tick_params(axis="x", rotation=45)

    fig.suptitle(f"{crop_display} 生產成本分析", fontsize=14)
    plt.tight_layout()
    plt.show()
else:
    print("無生產成本資料")"""))

    # ================================================================
    # 第 7 章：相關性分析
    # ================================================================
    cells.append(md("## 7. 相關性分析"))

    cells.append(code(f"""\
# 關鍵特徵相關性矩陣
corr_cols = ["avg_price", "total_volume", "high_price", "low_price",
             "market_count", "variety_count", "tap_volume",
             "total_planted_area", "total_production", "cost_per_kg"]
corr_cols = [c for c in corr_cols if c in daily.columns]

corr_matrix = daily[corr_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f",
            cmap="RdBu_r", center=0, ax=ax, linewidths=0.5)
ax.set_title(f"{crop_display} 特徵相關性矩陣", fontsize=14)
plt.tight_layout()
plt.show()"""))

    cells.append(code(f"""\
# ACF / PACF
price_clean = daily.set_index("date")["avg_price"].dropna()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
plot_acf(price_clean, lags=60, ax=ax1, title=f"{crop_display} 價格自相關 (ACF)")
plot_pacf(price_clean, lags=60, ax=ax2, title=f"{crop_display} 價格偏自相關 (PACF)", method="ywm")
plt.tight_layout()
plt.show()"""))

    cells.append(code(f"""\
# 滯後相關分析：交易量領先/落後價格
if "total_volume" in daily.columns and "avg_price" in daily.columns:
    max_lag = 30
    lag_corrs = []
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            corr = daily["total_volume"].iloc[:lag].corr(daily["avg_price"].iloc[-lag:])
        elif lag > 0:
            corr = daily["total_volume"].iloc[lag:].corr(daily["avg_price"].iloc[:-lag])
        else:
            corr = daily["total_volume"].corr(daily["avg_price"])
        lag_corrs.append((lag, corr))

    lag_df = pd.DataFrame(lag_corrs, columns=["lag", "correlation"])

    fig, ax = plt.subplots(figsize=(12, 5))
    colors = [MAIN_COLOR if c >= 0 else ALERT_COLOR for c in lag_df["correlation"]]
    ax.bar(lag_df["lag"], lag_df["correlation"], color=colors, alpha=0.7)
    ax.set_title(f"{crop_display} 交易量-價格滯後相關", fontsize=14)
    ax.set_xlabel("滯後天數（負 = 量領先價格，正 = 量落後價格）")
    ax.set_ylabel("相關係數")
    ax.axhline(y=0, color="black", linewidth=0.5)
    plt.tight_layout()
    plt.show()"""))

    # ================================================================
    # 第 8 章：建模前評估
    # ================================================================
    cells.append(md("## 8. 建模前評估"))

    cells.append(code(f"""\
# ADF 定態性檢定
def adf_test(series, name):
    \"\"\"執行 ADF 檢定並回傳結果。\"\"\"
    result = adfuller(series.dropna(), autolag="AIC")
    print(f"=== {{name}} ADF 檢定 ===")
    print(f"  ADF 統計量: {{result[0]:.4f}}")
    print(f"  p-value:    {{result[1]:.6f}}")
    print(f"  使用滯後:   {{result[2]}}")
    print(f"  觀測數:     {{result[3]}}")
    for key, val in result[4].items():
        print(f"  臨界值 {{key}}: {{val:.4f}}")
    if result[1] < 0.05:
        print(f"  結論: 拒絕單根假設 → 序列為定態 ✓")
    else:
        print(f"  結論: 無法拒絕單根假設 → 序列為非定態 ✗")
    print()
    return result[1]

if "avg_price" in daily.columns:
    p_price = adf_test(daily["avg_price"], f"{crop_display} 均價")

if "total_volume" in daily.columns:
    p_vol = adf_test(daily["total_volume"], f"{crop_display} 交易量")

# 差分後再測
if "avg_price" in daily.columns:
    price_diff = daily["avg_price"].diff().dropna()
    adf_test(price_diff, f"{crop_display} 均價（一階差分）")"""))

    cells.append(code(f"""\
# 特徵重要性初步排序（與 avg_price 的相關性）
if "avg_price" in daily.columns:
    numeric_cols = daily.select_dtypes(include=[np.number]).columns
    exclude = {{"avg_price", "is_trading_day"}}
    feature_cols = [c for c in numeric_cols if c not in exclude]

    corrs = daily[feature_cols].corrwith(daily["avg_price"]).abs().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 8))
    top_n = min(20, len(corrs))
    corrs.head(top_n).plot(kind="barh", ax=ax, color=MAIN_COLOR)
    ax.set_title(f"{crop_display} 特徵與均價的相關性（前 {{top_n}} 名）", fontsize=14)
    ax.set_xlabel("|相關係數|")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.show()"""))

    cells.append(code(f"""\
# 資料品質摘要 & 建模建議
print("=" * 60)
print(f"  {crop_display} 資料品質摘要")
print("=" * 60)
print(f"  總天數:       {{len(daily)}}")
print(f"  交易日:       {{daily['is_trading_day'].sum()}}")
print(f"  日期範圍:     {{daily['date'].min().date()}} ~ {{daily['date'].max().date()}}")
if "avg_price" in daily.columns:
    print(f"  均價範圍:     {{daily['avg_price'].min():.1f}} ~ {{daily['avg_price'].max():.1f}} 元/公斤")
    print(f"  均價平均:     {{daily['avg_price'].mean():.1f}} 元/公斤")
    print(f"  均價缺值率:   {{daily['avg_price'].isnull().mean()*100:.1f}}%")
if not town.empty:
    print(f"  農情年度:     {{int(town['year'].min())}} ~ {{int(town['year'].max())}}")
if not cost.empty:
    print(f"  成本年度:     {{int(cost['year'].min())}} ~ {{int(cost['year'].max())}}")
print()
print("建模建議:")
print("  1. 價格序列可能為非定態，建議使用差分或 Prophet 自動處理")
print("  2. 交易量可作為重要外生變數")
print("  3. 月份/季節具有明顯週期性，可做為 regressor")
print("  4. 注意 lag 特徵的 NaN 需在訓練時處理")
print("=" * 60)"""))

    # 組裝 notebook 結構
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.13.0",
            },
        },
        "cells": cells,
    }

    # 移除每個 cell 最後一行的尾端換行
    for cell in notebook["cells"]:
        if cell["source"]:
            cell["source"][-1] = cell["source"][-1].rstrip("\n")

    return notebook


def main():
    """主程式：產生甘藍與文心蘭的 EDA Notebook 並寫入 notebooks/ 目錄。"""
    out_dir = Path(__file__).resolve().parent.parent / "notebooks"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 甘藍
    nb_cabbage = build_notebook("甘藍", "甘藍")
    cabbage_path = out_dir / "eda_cabbage.ipynb"
    cabbage_path.write_text(json.dumps(nb_cabbage, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已產生: {cabbage_path}")

    # 文心蘭
    nb_oncidium = build_notebook("文心蘭", "文心蘭")
    oncidium_path = out_dir / "eda_oncidium.ipynb"
    oncidium_path.write_text(json.dumps(nb_oncidium, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已產生: {oncidium_path}")


if __name__ == "__main__":
    main()
