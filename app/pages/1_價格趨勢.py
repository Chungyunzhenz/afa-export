"""
=============================================================================
 模組名稱：價格趨勢（Price Trend Page）
 檔案說明：價格趨勢分析頁面，提供歷史價格走勢的多維度視覺化分析。
          包含高／中／低價格帶區間圖（含加權平均線）、滾動平均價格
          （7／14／30 日均線）、以及 7 日價格波動率圖表。側邊欄提供
          日期範圍篩選功能，可動態調整分析區間。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

# 確保專案根目錄在 sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.dashboard import load_processed_data

# 頁面基本設定
st.set_page_config(page_title="價格趨勢", page_icon="📈", layout="wide")
st.title("📈 價格趨勢")

# 載入每日交易資料（鄉鎮年度資料在此頁不使用）
daily_df, _ = load_processed_data("甘藍")

if daily_df.empty:
    st.error("找不到處理後的資料。")
    st.stop()

# --- 側欄日期篩選 ---
min_date = daily_df["date"].min().date()
max_date = daily_df["date"].max().date()

with st.sidebar:
    st.header("篩選條件")
    date_range = st.date_input(
        "日期範圍",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

# 根據使用者選取的日期範圍篩選資料
if isinstance(date_range, tuple) and len(date_range) == 2:
    start, end = date_range
    mask = (daily_df["date"].dt.date >= start) & (daily_df["date"].dt.date <= end)
    df = daily_df[mask].copy()
else:
    df = daily_df.copy()

if df.empty:
    st.warning("所選日期範圍內無資料。")
    st.stop()

# --- 高中低價區間圖 ---
# 以上價與下價構成填充區間，中間疊加均價折線
st.subheader("高中低價區間")

fig_band = go.Figure()
# 上價線（隱藏，作為填充區間的上界）
fig_band.add_trace(go.Scatter(
    x=df["date"], y=df["high_price"],
    name="上價", line=dict(width=0), showlegend=False,
))
# 下價線（填充至上價線之間，形成價格區間帶）
fig_band.add_trace(go.Scatter(
    x=df["date"], y=df["low_price"],
    name="價格區間 (上價–下價)", fill="tonexty",
    fillcolor="rgba(68, 168, 106, 0.2)",
    line=dict(width=0),
))
# 均價折線（加權平均價格）
fig_band.add_trace(go.Scatter(
    x=df["date"], y=df["avg_price"],
    name="均價", line=dict(color="#EF553B", width=2),
))
fig_band.update_layout(
    yaxis_title="元/公斤", hovermode="x unified", height=380,
)
st.plotly_chart(fig_band, use_container_width=True)

# --- 滾動平均線 ---
# 顯示 7 日、14 日、30 日移動平均線與每日均價的比較
st.subheader("滾動平均價格")

fig_ma = go.Figure()
# 每日均價（淡色底線）
fig_ma.add_trace(go.Scatter(
    x=df["date"], y=df["avg_price"],
    name="每日均價", line=dict(color="rgba(0,0,0,0.3)", width=1),
))

# 各期間滾動平均線的欄位名稱、標籤與顏色對應
ma_cols = {
    "avg_price_rolling_mean_7": ("7 日均線", "#636EFA"),
    "avg_price_rolling_mean_14": ("14 日均線", "#EF553B"),
    "avg_price_rolling_mean_30": ("30 日均線", "#00CC96"),
}
for col, (label, color) in ma_cols.items():
    if col in df.columns:
        fig_ma.add_trace(go.Scatter(
            x=df["date"], y=df[col],
            name=label, line=dict(color=color, width=2),
        ))

fig_ma.update_layout(
    yaxis_title="元/公斤", hovermode="x unified", height=380,
)
st.plotly_chart(fig_ma, use_container_width=True)

# --- 波動率 ---
# 以 7 日滾動標準差衡量價格波動程度
st.subheader("價格波動率 (7 日)")

if "price_volatility_7d" in df.columns:
    fig_vol = go.Figure()
    fig_vol.add_trace(go.Scatter(
        x=df["date"], y=df["price_volatility_7d"],
        name="7 日波動率", fill="tozeroy",
        fillcolor="rgba(255, 127, 14, 0.3)",
        line=dict(color="#FF7F0E", width=2),
    ))
    fig_vol.update_layout(
        yaxis_title="波動率", hovermode="x unified", height=320,
    )
    st.plotly_chart(fig_vol, use_container_width=True)
else:
    st.info("波動率資料尚未計算。")
