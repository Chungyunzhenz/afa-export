"""
=============================================================================
 模組名稱：run_cost_analysis
 檔案說明：執行農糧生產成本分析，包含五大分析項目：損益平衡警示、利潤率預測、
           成本結構趨勢、ROI 模擬、敏感度分析，並輸出分析報告至終端機與 CSV。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

# 專案根目錄加入 sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.model.cost_predictor import (
    breakeven_alert,
    cost_sensitivity_analysis,
    cost_structure_trend,
    planting_roi_simulation,
    profit_margin_forecast,
)
from src.utils import load_latest_csv as _load_latest_csv


def load_latest_csv(directory: Path, prefix: str) -> pd.DataFrame:
    """向後相容的包裝，呼叫共用函式並保留 verbose 輸出。"""
    return _load_latest_csv(directory, prefix, verbose=True)


def fmt_money(val) -> str:
    """
    格式化金額，加千分位分隔符號。

    Parameters
    ----------
    val : float | None
        金額數值

    Returns
    -------
    str
        格式化後的字串（如 "1,234,567"）；None 時回傳 "N/A"
    """
    if val is None:
        return "N/A"
    return f"{val:,.0f}"


def fmt_pct(val) -> str:
    """
    格式化百分比，附帶正負號。

    Parameters
    ----------
    val : float | None
        百分比數值

    Returns
    -------
    str
        格式化後的百分比字串；None 時回傳 "N/A"
    """
    if val is None:
        return "N/A"
    return f"{val:+.1f}%" if val >= 0 else f"{val:.1f}%"


# 預警燈號中文對照
ALERT_LABEL = {
    "RED": "[!!!] 警戒",
    "YELLOW": "[!!] 注意",
    "GREEN": "[OK] 正常",
    "UNKNOWN": "[??] 未知",
}


def run_crop_analysis(crop_name: str) -> None:
    """
    執行單一作物的完整成本分析，包含 (a)~(e) 五個子項目。

    Parameters
    ----------
    crop_name : str
        作物名稱（如 "甘藍" 或 "文心蘭"）
    """
    proc_dir = config.processed_dir_for(crop_name)
    print(f"\n{'=' * 70}")
    print(f"  {crop_name} — 成本分析報告")
    print(f"  分析日期: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'=' * 70}")

    # --- 載入資料 ---
    print(f"\n[資料載入]")
    cost = load_latest_csv(proc_dir, f"cost_annual_{crop_name}_")
    daily = load_latest_csv(proc_dir, f"daily_{crop_name}_")
    town = load_latest_csv(proc_dir, f"town_crop_annual_{crop_name}_")

    if cost.empty:
        print(f"  無成本資料，跳過 {crop_name}")
        return

    if "date" in daily.columns:
        daily["date"] = pd.to_datetime(daily["date"])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # =========================================================
    # (a) 損益平衡預警
    # =========================================================
    print(f"\n{'─' * 70}")
    print(f"  (a) 損益平衡預警")
    print(f"{'─' * 70}")

    alert = breakeven_alert(cost, daily)
    alert_label = ALERT_LABEL.get(alert["alert_level"], alert["alert_level"])
    print(f"  預警燈號:          {alert_label}")
    print(f"  最新成本 ({alert.get('cost_year', '?')}年): {alert['latest_cost_per_kg']} 元/公斤")
    print(f"  近30日均價:        {alert['recent_avg_price']} 元/公斤")
    print(f"  利潤空間:          {alert['margin']} 元/公斤 ({fmt_pct(alert['margin_pct'])})")
    print(f"  價格趨勢斜率:      {alert['trend_slope']} 元/天")
    if alert["estimated_days_to_breach"] is not None:
        print(f"  預估觸及損益平衡:  約 {alert['estimated_days_to_breach']} 天後")
    else:
        print(f"  預估觸及損益平衡:  目前趨勢安全 / 不適用")

    # =========================================================
    # (b) 利潤率預測
    # =========================================================
    print(f"\n{'─' * 70}")
    print(f"  (b) 利潤率預測（歷史 + 未來 3 年）")
    print(f"{'─' * 70}")

    forecast = profit_margin_forecast(cost, daily)
    if not forecast.empty:
        # 只顯示最近 5 年歷史 + 3 年預測
        display_df = forecast.tail(5 + 3).copy()
        display_df.columns = ["年度", "類型", "成本(元/kg)", "售價(元/kg)", "利潤(元/kg)", "利潤率(%)"]
        print(display_df.to_string(index=False))

        print(f"\n  回歸模型:")
        print(f"    成本趨勢: 每年 +{forecast.attrs.get('cost_slope', '?')} 元/kg (R2={forecast.attrs.get('cost_r2', '?')})")
        price_slope = forecast.attrs.get('price_slope', 0)
        print(f"    售價趨勢: 每年 {price_slope:+.4f} 元/kg (R2={forecast.attrs.get('price_r2', '?')})")

        # 儲存預測結果
        out_path = proc_dir / f"cost_analysis_profit_forecast_{crop_name}_{timestamp}.csv"
        forecast.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"  已儲存: {out_path.name}")

    # =========================================================
    # (c) 成本結構趨勢
    # =========================================================
    print(f"\n{'─' * 70}")
    print(f"  (c) 成本結構趨勢分析")
    print(f"{'─' * 70}")

    structure = cost_structure_trend(cost)
    if not structure.empty:
        display_cols = ["label", "first_year", "last_year", "first_value", "last_value", "cagr_pct", "avg_share_pct", "is_fastest"]
        display_df = structure[display_cols].copy()
        display_df.columns = ["項目", "起始年", "結束年", "起始值", "結束值", "CAGR(%)", "佔比(%)", "最快"]
        print(display_df.to_string(index=False))

        fastest = structure[structure["is_fastest"]].iloc[0]
        print(f"\n  ==> 成長最快: {fastest['label']}（CAGR {fastest['cagr_pct']}%）")

        out_path = proc_dir / f"cost_analysis_structure_{crop_name}_{timestamp}.csv"
        structure.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"  已儲存: {out_path.name}")

    # =========================================================
    # (d) 種植收益模擬
    # =========================================================
    print(f"\n{'─' * 70}")
    print(f"  (d) 種植收益模擬")
    print(f"{'─' * 70}")

    # 分別模擬 1、5、10 公頃的投資報酬
    roi_rows = []
    for area in [1.0, 5.0, 10.0]:
        roi = planting_roi_simulation(cost, town, daily, area)
        roi_rows.append(roi)
        print(f"\n  === 種植面積: {area} 公頃 ===")
        print(f"  平均單產:    {fmt_money(roi['avg_yield_per_ha'])} 公斤/公頃")
        print(f"  預期總產量:  {fmt_money(roi['expected_production_kg'])} 公斤")
        print(f"  近期均價:    {roi['recent_avg_price']} 元/公斤")
        print(f"  預期營收:    {fmt_money(roi['expected_revenue'])} 元")
        print(f"  生產成本:    {roi['cost_per_kg']} 元/公斤")
        print(f"  預期總成本:  {fmt_money(roi['expected_cost'])} 元")
        print(f"  預期利潤:    {fmt_money(roi['expected_profit'])} 元")
        print(f"  投資報酬率:  {fmt_pct(roi['roi_pct'])}")

    roi_df = pd.DataFrame(roi_rows)
    out_path = proc_dir / f"cost_analysis_roi_sim_{crop_name}_{timestamp}.csv"
    roi_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n  已儲存: {out_path.name}")

    # =========================================================
    # (e) 成本敏感度分析
    # =========================================================
    print(f"\n{'─' * 70}")
    print(f"  (e) 成本敏感度分析")
    print(f"{'─' * 70}")

    sensitivity = cost_sensitivity_analysis(cost)
    if not sensitivity.empty:
        display_cols = ["label", "base_value", "change_pct", "delta", "new_profit", "profit_change_pct"]
        display_df = sensitivity[display_cols].copy()
        display_df.columns = ["項目", "基準值", "變動", "變動額", "新利潤", "利潤變動(%)"]
        print(display_df.to_string(index=False))

        max_label = sensitivity.attrs.get("max_impact_label", "?")
        print(f"\n  ==> 影響最大的成本因子: {max_label}")

        out_path = proc_dir / f"cost_analysis_sensitivity_{crop_name}_{timestamp}.csv"
        sensitivity.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"  已儲存: {out_path.name}")
    else:
        print("  無足夠成本項目進行敏感度分析")


def main() -> None:
    """主程式：對所有有成本資料的作物執行完整成本分析。"""
    print("=" * 70)
    print("  農糧生產成本分析系統")
    print("=" * 70)

    for crop_name in ["甘藍", "文心蘭"]:
        proc_dir = config.processed_dir_for(crop_name)
        if not proc_dir.exists():
            print(f"\n  [跳過] {crop_name}: 資料目錄不存在 ({proc_dir})")
            continue
        cost_files = list(proc_dir.glob(f"cost_annual_{crop_name}_*.csv"))
        if not cost_files:
            print(f"\n  [跳過] {crop_name}: 無成本資料")
            continue
        run_crop_analysis(crop_name)

    print(f"\n{'=' * 70}")
    print("  分析完成")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
