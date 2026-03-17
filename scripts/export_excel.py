"""
=============================================================================
 模組名稱：export_excel
 檔案說明：合併 data/raw/ 下的原始 CSV 檔案，匯出為格式化 Excel 檔案，
           包含凍結標題列與自動調整欄寬功能。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

import glob
import os
import sys

import pandas as pd
from openpyxl.utils import get_column_letter

# 專案根目錄與原始資料目錄
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")


def merge_csvs(pattern: str) -> pd.DataFrame:
    """
    讀取符合 pattern 的所有 CSV 並合併為一個 DataFrame。

    Parameters
    ----------
    pattern : str
        檔案名稱匹配模式（如 "transactions_甘藍_*.csv"）

    Returns
    -------
    pd.DataFrame
        合併後的 DataFrame；若無檔案則回傳空 DataFrame
    """
    files = sorted(glob.glob(os.path.join(RAW_DIR, pattern)))
    if not files:
        print(f"  找不到符合 {pattern} 的檔案，跳過")
        return pd.DataFrame()
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        print(f"  讀取 {os.path.basename(f)}: {len(df)} 筆")
        dfs.append(df)
    merged = pd.concat(dfs, ignore_index=True)
    print(f"  合計: {len(merged)} 筆")
    return merged


def auto_adjust_and_freeze(filepath: str) -> None:
    """
    對已寫入的 Excel 檔案進行格式化：凍結第一列、自動調整欄寬。

    Parameters
    ----------
    filepath : str
        Excel 檔案路徑
    """
    from openpyxl import load_workbook

    wb = load_workbook(filepath)
    ws = wb.active

    # 凍結第一列（標題列）
    ws.freeze_panes = "A2"

    # 自動調整欄寬（中文字元以 2 倍寬度計算）
    for col_idx, col_cells in enumerate(ws.columns, 1):
        max_length = 0
        for cell in col_cells:
            val = str(cell.value) if cell.value is not None else ""
            length = sum(2 if ord(c) > 127 else 1 for c in val)
            max_length = max(max_length, length)
        adjusted_width = min(max_length + 2, 50)
        ws.column_dimensions[get_column_letter(col_idx)].width = adjusted_width

    wb.save(filepath)


def export_one(csv_pattern: str, output_name: str) -> None:
    """
    合併符合 pattern 的 CSV 並匯出為格式化的 Excel 檔案。

    Parameters
    ----------
    csv_pattern : str
        CSV 檔案匹配模式
    output_name : str
        輸出 Excel 檔名
    """
    print(f"\n{'='*50}")
    print(f"匯出: {output_name}")
    print(f"{'='*50}")

    df = merge_csvs(csv_pattern)
    if df.empty:
        return

    output_path = os.path.join(RAW_DIR, output_name)
    df.to_excel(output_path, index=False, engine="openpyxl")
    auto_adjust_and_freeze(output_path)
    print(f"  已儲存: {output_path}")


def main():
    """主程式：依序匯出交易行情、產銷履歷、農情調查三類 Excel 檔案。"""
    # 交易行情：合併所有季度 CSV
    export_one("transactions_甘藍_*.csv", "交易行情_甘藍.xlsx")

    # 產銷履歷：合併所有 TAP CSV
    export_one("tap_甘藍_*.csv", "產銷履歷_甘藍.xlsx")

    # 農情調查
    export_one("town_crop_甘藍_*.csv", "農情調查_甘藍.xlsx")

    print("\n完成！")


if __name__ == "__main__":
    main()
