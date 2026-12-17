"""入口层校验。保持输入行序、列类型及有效样本，不改写模型默认值。"""

import inspect
import re

import numpy as np
import pandas as pd

from .common import _normalize_dates


COLUMNS = dict(date_col="date", code_col="Stkcd", ret_col="futret",
               industry_col="industry", total_cap_col="total_cap", float_cap_col="float_cap",
               label_end_col=None)


def options(values, allowed, name):
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ValueError(f"{name} 必须为对象。")
    unknown = values.keys() - set(allowed)
    if unknown:
        raise ValueError(f"{name} 含未知字段 {sorted(unknown)}。")
    return dict(values)


def names(values, name):
    if isinstance(values, (str, set, frozenset, dict)) or values is None:
        raise ValueError(f"{name} 必须是有序列名列表。")
    items = list(values)
    if not items or not all(isinstance(x, str) and x.strip() for x in items) or len(set(items)) != len(items):
        raise ValueError(f"{name} 需含非空、不重复的列名。")
    return items


def mapping(columns):
    supplied = options(columns, COLUMNS, "columns")
    fields = {**COLUMNS, **supplied}
    names([v for k, v in fields.items() if k != "label_end_col" or v is not None], "columns")
    if fields["ret_col"] in ("date", "Stkcd", "sig"):
        raise ValueError("收益列名不能与固定输出列重名。")
    return fields


def require(frame, columns):
    absent = [x for x in dict.fromkeys(columns) if x not in frame]
    if absent:
        raise ValueError(f"面板缺少列 {absent}。")


def validate_panel(data, features, fields, method, label_end):
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique or data.empty:
        raise ValueError("输入须为非空 DataFrame，列名必须唯一。")
    date, code, ret = (fields[k] for k in ("date_col", "code_col", "ret_col"))
    protected = {date, code, ret, fields["label_end_col"], label_end, "label_end", "futret"}
    if protected.intersection(features):
        raise ValueError("因子中含日期、股票代码、未来收益或标签结束日。")
    if label_end is not None and label_end in {date, code, ret}:
        raise ValueError("标签结束日不能与日期、股票代码或收益列重名。")
    required = [date, code, *features]
    if method not in ("equal", "pca"):
        required.append(ret)
        if label_end is not None:
            required.append(label_end)
    require(data, required)
    dates = _normalize_dates(data[date], date, strict=method == "rf")
    codes = data[code].astype("string")
    if dates.isna().any() or codes.isna().any() or codes.str.strip().eq("").any():
        raise ValueError("日期或股票代码缺失。")
    keys = pd.DataFrame({"date": dates.to_numpy(), "code": codes.to_numpy()})
    if keys.duplicated().any():
        raise ValueError("规范化后存在重复的日期和股票代码组合。")
    if label_end is not None and method not in ("equal", "pca", "rf"):
        ends = _normalize_dates(data[label_end], label_end)
        if (ends.notna() & (ends <= dates)).any():
            raise ValueError("有值的标签结束日必须晚于形成日。")
    if ret not in data:
        data = data.assign(**{ret: np.nan})
    return data, dates


def validate_params(method, params):
    choices = {
        "missing_policy": ("propagate", "ignore"), "missing_normalization": ("sum", "l1"),
        "ic_kind": ("spearman", "pearson"), "covariance": ("ledoit_wolf", "sample"),
        "decay": (None, "linear", "exponential"), "negative": ("allow_reverse", "clip_zero"),
        "freq": ("d", "w", "m", "y"), "outlier": (None, "mad", "std", "quantile"),
        "outlier_action": ("trim", "winsor"), "rank_scale": ("unit", "centered", "signed"),
    }
    for key, choices_ in choices.items():
        if key in params and params[key] not in choices_:
            raise ValueError(f"{method} 的 {key} 仅支持 {choices_}。")
    for key in ("half_life", "std_floor"):
        if key in params:
            val = params[key]
            if (isinstance(val, (bool, np.bool_)) or
                    not isinstance(val, (int, float, np.integer, np.floating)) or
                    not np.isfinite(val) or val <= 0):
                raise ValueError(f"{key} 必须为正有限数。")
    for key in ("annualize", "normalize", "return_weight", "return_diagnostics",
                "rank", "neutralize", "zscore"):
        if key in params and not isinstance(params[key], (bool, np.bool_)):
            raise ValueError(f"{key} 必须为布尔值。")
    for key in ("min_periods", "min_stocks", "label_lag", "rebalance_every", "window"):
        if key not in params or (key == "window" and params[key] is None):
            continue
        value = params[key]
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{key} 必须是正整数。")
    if "windows" in params:
        wins = params["windows"]
        if not isinstance(wins, (list, tuple)) or not wins:
            raise ValueError("ICIR 的 windows 必须为非空列表或元组。")
        for win in wins:
            validate_params(method, {"window": win})
        weights = params.get("window_weights")
        if weights is not None:
            w = np.asarray(weights, dtype=float)
            if w.shape != (len(wins),) or not np.isfinite(w).all() or w.sum() == 0:
                raise ValueError("window_weights 必须与 windows 等长、有限且和不为零。")


def effective(function, supplied):
    """由函数签名获取实际默认值，拒绝未声明的参数。"""
    bound = inspect.signature(function).bind(None, None, **supplied)
    bound.apply_defaults()
    return {k: v for k, v in bound.arguments.items() if k not in ("data", "feature_cols")}


def check_result(frame, source, dates, fields):
    expected = ["date", "Stkcd", "sig", fields["ret_col"]]
    if list(frame.columns) != expected or len(frame) != len(source):
        raise RuntimeError("融合结果的行数或列名异常。")
    for key, ref in (("date", dates), ("Stkcd", source[fields["code_col"]]),
                     (fields["ret_col"], source[fields["ret_col"]])):
        pd.testing.assert_series_equal(frame[key].reset_index(drop=True), ref.reset_index(drop=True),
                                       check_names=False, check_dtype=False,
                                       check_categorical=False, check_exact=True)
    if np.isinf(frame.sig.to_numpy(dtype=float)).any():
        raise ValueError("信号含无穷值，请检查输入和参数。")


def ordered_layers(layers, original):
    """拓扑排序，允许先声明最终层。禁止原列覆盖、循环和未定义引用。"""
    if not isinstance(layers, list) or not layers:
        raise ValueError("layers 需要非空列表。")
    pending, taken = {}, {str(x).casefold() for x in original} | {"combined"}
    for raw in layers:
        layer = options(raw, {"name", "method", "features", "preprocess_mode", "preprocess_params",
                              "rf_preprocess_params", "method_params", "return_diagnostics"}, "layer")
        name = layer.get("name")
        if (not isinstance(name, str) or not re.fullmatch(r"[\w-][\w.-]*", name)
                or name.casefold() in taken):
            raise ValueError(f"层名非法、重复或与现有字段冲突 {name!r}。")
        taken.add(name.casefold())
        layer["features"] = names(layer.get("features"), "features")
        pending[name] = layer
    known = set(original)
    for layer in pending.values():
        absent = set(layer["features"]) - known - pending.keys()
        if absent:
            raise ValueError(f"未定义的因子或层名 {sorted(absent)}。")
    while pending:
        ready = [n for n, layer in pending.items() if set(layer["features"]) <= known]
        if not ready:
            raise ValueError(f"层间存在循环依赖 {list(pending)}。")
        for name in ready:
            known.add(name)
            yield pending.pop(name)
