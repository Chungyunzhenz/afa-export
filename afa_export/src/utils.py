"""
=============================================================================
 模組名稱：utils
 檔案說明：共用工具函式，供多個腳本引用，避免重複實作。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

from pathlib import Path

import pandas as pd


def load_latest_csv(
    directory: Path, prefix: str, verbose: bool = False
) -> pd.DataFrame:
    """
    從目錄中載入最新的 CSV 檔案（依檔名排序取最後一個）。

    Parameters
    ----------
    directory : Path
        搜尋目標目錄
    prefix : str
        檔名前綴（如 "daily_甘藍_"）
    verbose : bool
        是否印出載入訊息

    Returns
    -------
    pd.DataFrame
        讀取到的資料；若無檔案則回傳空 DataFrame
    """
    files = sorted(directory.glob(f"{prefix}*.csv"))
    if not files:
        if verbose:
            print(f"  [警告] 找不到 {prefix}*.csv in {directory}")
        return pd.DataFrame()
    filepath = files[-1]
    df = pd.read_csv(filepath)
    if verbose:
        print(f"  載入 {filepath.name} ({len(df)} 筆)")
    return df


def find_latest_file(directory: Path, pattern: str) -> "Path | None":
    """
    找到目錄中符合 glob pattern 的最新檔案（依檔名反向排序取第一個）。

    Parameters
    ----------
    directory : Path
        搜尋目標目錄
    pattern : str
        glob 匹配模式（如 "model_comparison_甘藍_*.csv"）

    Returns
    -------
    Path | None
        找到的檔案路徑；若無則回傳 None
    """
    files = sorted(directory.glob(pattern), reverse=True)
    return files[0] if files else None
