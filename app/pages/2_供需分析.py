"""
=============================================================================
 模組名稱：供需分析（Supply-Demand Analysis Page）
 檔案說明：供需分析頁面，透過多種視覺化圖表呈現農產品的供需狀況。
          包含交易量堆疊長條圖（批發＋產銷履歷）、市場數與品種數雙軸
          趨勢圖、年度種植面積與產量趨勢圖，以及供給指數時序圖（含
          注意與警戒閾值線）。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# 確保專案根目錄在 sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.dashboard import load_processed_data

# 頁面基本設定
st.set_page_config(page_title="供需分析", page_icon="📊", layout="wide")
st.title("📊 供需分析")

# 載入每日交易資料與鄉鎮年度農情調查資料
daily_df, town_df = load_processed_data("甘藍")

if daily_df.empty:
    st.error("找不到處理後的資料。")
    st.stop()

# --- 交易量 + TAP 交易量 ---
# 以堆疊長條圖呈現批發交易量與產銷履歷交易量的每日分佈
st.subheader("交易量趨勢")

# 僅篩選交易日資料
trading = daily_df[daily_df["is_trading_day"] == True].copy()  # noqa: E712

fig_vol = go.Figure()
# 批發市場交易量（單位轉換為公噸）
fig_vol.add_trace(go.Bar(
    x=trading["date"],
    y=trading["total_volume"] / 1000,
    name="批發交易量 (公噸)",
    marker_color="rgba(55, 128, 191, 0.7)",
))

# 產銷履歷交易量（若有 TAP 欄位則堆疊顯示）
if "tap_volume" in trading.columns:
    fig_vol.add_trace(go.Bar(
        x=trading["date"],
        y=trading["tap_volume"] / 1000,
        name="產銷履歷交易量 (公噸)",
        marker_color="rgba(50, 171, 96, 0.7)",
    ))

fig_vol.update_layout(
    barmode="stack",
    yaxis_title="公噸",
    hovermode="x unified",
    height=400,
)
st.plotly_chart(fig_vol, use_container_width=True)

# --- 市場數 / 品種數 ---
# 以雙 Y 軸圖呈現參與交易的市場數量與品種數量變化
st.subheader("市場數 / 品種數")

fig_count = make_subplots(specs=[[{"secondary_y": True}]])

# 左 Y 軸：市場數
if "market_count" in trading.columns:
    fig_count.add_trace(go.Scatter(
        x=trading["date"], y=trading["market_count"],
        name="市場數", line=dict(color="#636EFA", width=2),
        mode="lines+markers", marker=dict(size=4),
    ), secondary_y=False)

# 右 Y 軸：品種數
if "variety_count" in trading.columns:
    fig_count.add_trace(go.Scatter(
        x=trading["date"], y=trading["variety_count"],
        name="品種數", line=dict(color="#EF553B", width=2),
        mode="lines+markers", marker=dict(size=4),
    ), secondary_y=True)

fig_count.update_layout(
    hovermode="x unified", height=350,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
fig_count.update_yaxes(title_text="市場數", secondary_y=False)
fig_count.update_yaxes(title_text="品種數", secondary_y=True)
st.plotly_chart(fig_count, use_container_width=True)

# --- 年度面積與產量 ---
# 以長條圖與折線圖（雙 Y 軸）呈現歷年種植面積與總產量趨勢
st.subheader("年度種植面積與產量")

if town_df.empty:
    st.info("無農情調查年度資料。")
else:
    fig_annual = make_subplots(specs=[[{"secondary_y": True}]])

    # 左 Y 軸：種植面積長條圖
    fig_annual.add_trace(go.Bar(
        x=town_df["year"].astype(str),
        y=town_df["total_planted_area"],
        name="種植面積 (公頃)",
        marker_color="rgba(55, 128, 191, 0.7)",
    ), secondary_y=False)

    # 右 Y 軸：總產量折線圖（單位轉換為公噸）
    fig_annual.add_trace(go.Scatter(
        x=town_df["year"].astype(str),
        y=town_df["total_production"] / 1000,
        name="總產量 (公噸)",
        line=dict(color="#EF553B", width=2),
        mode="lines+markers",
    ), secondary_y=True)

    fig_annual.update_layout(
        hovermode="x unified", height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig_annual.update_yaxes(title_text="面積 (公頃)", secondary_y=False)
    fig_annual.update_yaxes(title_text="產量 (公噸)", secondary_y=True)
    st.plotly_chart(fig_annual, use_container_width=True)

# --- 供給指數 ---
# 供給指數時序圖，加入注意（1.1）與警戒（1.2）閾值線
st.subheader("供給指數時序")

if "supply_index" in daily_df.columns and daily_df["supply_index"].notna().any():
    fig_si = go.Figure()
    fig_si.add_trace(go.Scatter(
        x=daily_df["date"], y=daily_df["supply_index"],
        name="供給指數", line=dict(color="#636EFA", width=2),
    ))
    # 閾值線：供給指數超過此值表示供給偏高，需注意或警戒
    fig_si.add_hline(y=1.1, line_dash="dash", line_color="orange",
                     annotation_text="注意 (1.1)")
    fig_si.add_hline(y=1.2, line_dash="dash", line_color="red",
                     annotation_text="警戒 (1.2)")
    fig_si.update_layout(yaxis_title="供給指數", hovermode="x unified", height=350)
    st.plotly_chart(fig_si, use_container_width=True)
else:
    st.info("供給指數資料不足（需累積多年農情調查資料）。")
