"""读入股票面板，在独立目录中保存一次融合的完整结果。"""

import csv
import json
import re
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pandas as pd


def read_panel(path, code_col="Stkcd", *, date_col="date", label_end_col="label_end"):
    """CSV 的股票代码和日期按文本读入，保留前导零，避免空结束日导致整列转浮点。"""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"找不到面板文件 {path}")
    suffix = path.suffix.lower()
    if suffix == ".feather":
        return pd.read_feather(path)
    if suffix == ".parquet":
        return pd.read_parquet(path, engine="pyarrow")
    if suffix != ".csv":
        raise ValueError("面板文件需为 Feather、Parquet 或 CSV。")
    # pandas 默认会为重复列名加后缀，因此读表之前先检查表头。
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f), [])
    if not header or len(header) != len(set(header)):
        raise ValueError("CSV 表头为空或含重复列名。")
    text_cols = {col: str for col in (code_col, date_col, label_end_col) if col}
    return pd.read_csv(path, encoding="utf-8-sig", dtype=text_cols, float_precision="round_trip")


def _json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"无法将 {type(value).__name__} 写入 JSON。")


def _write_json(path, data):
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=_json_value)
    path.write_text(text + "\n", encoding="utf-8")


def _write_signal(path, frame):
    if path.suffix == ".feather":
        frame.reset_index(drop=True).to_feather(path)
    elif path.suffix == ".parquet":
        frame.to_parquet(path, index=False, engine="pyarrow")
    else:
        frame.to_csv(path, index=False, encoding="utf-8-sig")


def _combined(results):
    """先校验原始行序、键和收益，再按位置拼接，避免重复键造成行数膨胀。"""
    first = next(iter(results.values())).signal.reset_index(drop=True)
    ret_col = first.columns[-1]
    keys = ["date", "Stkcd", ret_col]
    reference = first[keys]
    columns = {"date": first["date"], "Stkcd": first["Stkcd"]}
    for name, result in results.items():
        frame = result.signal.reset_index(drop=True)
        if list(frame.columns) != list(first.columns) or f"sig_{name}" == ret_col:
            raise ValueError(f"{name} 的输出列与合并表不兼容。")
        current = frame[keys]
        if not reference.equals(current):
            # RF 与普通方法可能分别返回 pandas 字符串类型与 object 类型。
            try:
                pd.testing.assert_frame_equal(reference, current, check_dtype=False,
                                              check_categorical=False, check_exact=True)
            except AssertionError as exc:
                raise ValueError(f"{name} 的日期、股票代码或收益与其他结果不一致。") from exc
        columns[f"sig_{name}"] = frame["sig"]
    columns[ret_col] = first[ret_col]
    return pd.DataFrame(columns)


def _safe_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[\w-][\w.-]*", name):
        raise ValueError(f"无效的输出名称 {name!r}。")
    return name


def save_results(results, config, *, directory, format="feather", save_diagnostics=True,
                 save_config=True, dropna=False, combined=True):
    """保存后返回目录。dropna 只影响单方法文件，合并表和覆盖率始终保留完整样本。"""
    if not results:
        raise ValueError("没有可保存的融合结果。")
    if format not in ("feather", "parquet", "csv"):
        raise ValueError("输出格式需为 feather、parquet 或 csv。")
    names = {_safe_name(name).casefold() for name in results}
    if len(names) != len(results) or "combined" in names:
        raise ValueError("输出名称不能重复，也不能使用保留名 combined。")
    root = Path(directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"fusion_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:12]}"
    # 先在同一文件系统写齐本次结果，失败时自动清理未完成的文件。
    with TemporaryDirectory(dir=root, prefix=".fusion-") as tmp:
        staged = Path(tmp) / "run"
        signals = staged / "signals"
        signals.mkdir(parents=True)
        diagnostics = staged / "diagnostics"
        if save_diagnostics:
            diagnostics.mkdir()
            coverage = []
        for name, result in results.items():
            frame = result.signal
            single = frame.dropna(subset=["sig"]) if dropna else frame
            _write_signal(signals / f"{name}.{format}", single)
            if save_diagnostics:
                counts = frame.groupby("date", sort=True)["sig"].agg(n_total="size", n_valid="count")
                counts["coverage"] = counts["n_valid"] / counts["n_total"]
                counts = counts.reset_index()
                counts.insert(0, "method", name)
                coverage.append(counts)
                for key, table in result.diagnostics.items():
                    path = diagnostics / f"{name}_{_safe_name(key)}.csv"
                    table.to_csv(path, index=False, encoding="utf-8-sig", mode="x")
        if combined and len(results) > 1:
            _write_signal(signals / f"combined.{format}", _combined(results))
        if save_diagnostics:
            pd.concat(coverage, ignore_index=True).to_csv(
                diagnostics / "signal_coverage.csv", index=False, encoding="utf-8-sig", mode="x")
        if save_config:
            _write_json(staged / "config.json", config)
        _write_json(staged / "summary.json", {name: result.summary for name, result in results.items()})
        staged.rename(target)
    return target
