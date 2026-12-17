"""共享日期、成熟窗口、缺失权重与统计估计。"""

from datetime import date as _rf_date, datetime as _rf_datetime
import re as _rf_re
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def _rf_dates(values, name, *, allow_missing=False):
    """日级日期：YYYYMMDD 整数/字符串、ISO 日期、日期对象；不把整数当纳秒。"""
    cache = {}

    def parse(value):
        if pd.isna(value) or (isinstance(value, str) and not value.strip()):
            if allow_missing:
                return np.nan
            raise ValueError(f"{name} 不得缺失。")
        key = (type(value), str(value))
        if key not in cache:
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} 含非法日期：{value!r}")
            if isinstance(value, (int, np.integer)):
                token = str(value)
            elif isinstance(value, (float, np.floating)) and np.isfinite(value) and value.is_integer():
                # 可空整数列常被 pandas 表示为 float；仅接受 8 位日历数值。
                token = str(int(value))
            elif isinstance(value, str):
                token = value.strip()
            elif isinstance(value, (_rf_date, _rf_datetime, pd.Timestamp, np.datetime64)):
                token = pd.Timestamp(value).strftime("%Y%m%d")
            else:
                raise ValueError(f"{name} 含非法日期：{value!r}")
            try:
                if _rf_re.fullmatch(r"\d{8}", token):
                    parsed = _rf_datetime.strptime(token, "%Y%m%d")
                elif _rf_re.match(r"^\d{4}-\d{2}-\d{2}(?:$|[ T])", token):
                    parsed = pd.Timestamp(token)
                else:
                    raise ValueError("日期须为 YYYYMMDD 或 ISO 格式")
                cache[key] = parsed.strftime("%Y%m%d")
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"{name} 含非法日期：{value!r}") from exc
        return cache[key]

    return pd.Series([parse(v) for v in values], index=values.index, dtype=object)


def _normalize_dates(values, name, *, strict=False, allow_missing=False):
    """普通面板沿用 pandas 整列转换。RF 逐值校验混合日期和空白结束日。"""
    if strict:
        return _rf_dates(values, name, allow_missing=allow_missing)
    return pd.to_datetime(values.astype(str)).dt.strftime("%Y%m%d")


def _label_end(data, dates, index, label_end_col, label_lag, *, strict=False):
    """dates 已规范化。按全截面取最晚结束日，任一行缺失则整期不可用。"""
    if label_end_col is None:
        return pd.Series(index, index=index, dtype=object if strict else None).shift(-label_lag)
    if strict and label_end_col not in data:
        raise ValueError(f"缺少标签结束日列：{label_end_col}")
    ends = _normalize_dates(data[label_end_col], label_end_col, strict=strict, allow_missing=True)
    if strict and (ends.notna() & (ends <= dates)).any():
        raise ValueError("有值的 label_end 必须严格晚于该行形成日。")
    # 先屏蔽缺失结束日所在的整期，避免 object 列中字符串和 NaN 比较。
    missing = ends.isna()
    if missing.any():
        incomplete = dates[missing].unique()
        keep = ~dates.isin(incomplete)
        ends, dates = ends[keep], dates[keep]
    result = ends.groupby(dates, sort=True).max().reindex(index)
    return result.astype(object) if strict else result


def _fuse(data, feature_cols, weights, date_col, code_col, ret_col,
          missing_policy="propagate", missing_normalization="sum", *, dates=None):
    """按缺失策略逐股融合；不填充特征，历史权重缺失时仍不出信号。"""
    if dates is None:
        dates = _normalize_dates(data[date_col], date_col)
    x = data[feature_cols].astype(float).replace([np.inf, -np.inf], np.nan).to_numpy()
    w = weights.reindex(dates).to_numpy() if isinstance(weights, pd.DataFrame) else weights.to_numpy()
    if missing_policy == "ignore":
        w = np.broadcast_to(w, x.shape)
        available = np.isfinite(x)
        active = np.where(available, w, 0)  # 缺失特征不参与分子、分母
        if missing_normalization == "l1":
            denominator = np.abs(active).sum(axis=1)
        elif missing_normalization == "sum":
            denominator = active.sum(axis=1)
        else:
            raise KeyError(missing_normalization)
        numerator = np.where(available, x * w, 0).sum(axis=1)
        sig = np.divide(numerator, denominator, out=np.full(len(x), np.nan),
                        where=np.abs(denominator) > 1e-12)
        sig[~np.isfinite(w).all(axis=1)] = np.nan
    else:
        sig = (x * w).sum(axis=1)
    return pd.DataFrame({"date": dates.to_numpy(), "Stkcd": data[code_col].to_numpy(),
                         "sig": sig, ret_col: data[ret_col].to_numpy()})


def _ic_data(data, feature_cols, ret_col, date_col, label_end_col,
             label_lag, ic_kind, min_stocks, *, dates=None):
    """在每个因子和收益的有效交集上计算 IC，沿用输入顺序。"""
    if dates is None:
        dates = _normalize_dates(data[date_col], date_col)
    columns = list(dict.fromkeys([*feature_cols, ret_col]))
    values = data[columns].replace([np.inf, -np.inf], np.nan)
    groups = values.groupby(dates, sort=True)
    records = []
    for _, part in groups:
        row = {}
        for col in feature_cols:
            pair = part[[col, ret_col]].dropna()
            row[col] = (pair[col].corr(pair[ret_col], method=ic_kind)
                        if len(pair) >= min_stocks and pair.nunique().min() > 1 else np.nan)
        records.append(row)
    ic = pd.DataFrame(records, index=sorted(dates.unique()), columns=feature_cols)
    return ic, _label_end(data, dates, ic.index, label_end_col, label_lag)


def _history(ic, end, date, window):
    """先截形成期，再要求标签严格早于当前日期。按有序索引定位窗口右端。"""
    if ic.index.is_monotonic_increasing:
        stop = ic.index.searchsorted(date, side="left")
        h = ic.iloc[:stop]
    else:
        h = ic.loc[ic.index < date]
    if window is not None:
        h = h.iloc[-window:]
    maturity = h if ic is end else end.reindex(h.index)
    return h.loc[maturity < date]


def _fusion_prepare(data, feature_cols, date_col, code_col, ret_col,
                    missing_policy, missing_normalization, *, rf_dates=None):
    """RF 已通过列名、必需列与面板键校验，可直接复用其日期。"""
    if rf_dates is None and (not feature_cols or len(set(feature_cols)) != len(feature_cols)):
        raise ValueError("feature_cols 必须非空且不能重复。")
    if set(feature_cols) & {date_col, code_col, ret_col}:
        raise ValueError("日期、代码、收益不能作为待融合特征。")
    if ret_col in ("date", "Stkcd", "sig"):
        raise ValueError("ret_col 不能与固定输出列 date/Stkcd/sig 重名。")
    if missing_policy not in ("propagate", "ignore"):
        raise ValueError("missing_policy 使用 propagate/ignore。")
    if missing_normalization not in ("sum", "l1"):
        raise ValueError("missing_normalization 使用 sum/l1。")
    if rf_dates is None:
        required = dict.fromkeys([date_col, code_col, ret_col, *feature_cols])
        absent = [col for col in required if col not in data.columns]
        if absent:
            raise ValueError(f"缺少输入列：{absent}；未知的未来收益请保留为 NaN。")
    d = data.reset_index(drop=True)
    if rf_dates is None or rf_dates.empty:
        # 空列也沿用 strftime 的输出类型。
        d[date_col] = _normalize_dates(d[date_col], date_col)
    else:
        # 按位置赋值，输入索引允许重复或乱序。
        d[date_col] = rf_dates.to_numpy()
    d[feature_cols] = d[feature_cols].astype(float).replace([np.inf, -np.inf], np.nan)
    return d


def _fusion_check_history(window, min_periods, min_stocks, label_lag, rebalance_every):
    for name, value in (("window", window), ("min_periods", min_periods),
                        ("min_stocks", min_stocks), ("label_lag", label_lag),
                        ("rebalance_every", rebalance_every)):
        if name == "window" and value is None:
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} 必须为正整数（window 可为 None）。")


def _fusion_return_data(d, feature_cols, date_col, ret_col, label_end_col,
                        label_lag, min_stocks, regression,
                        industry_col, total_cap_col, float_cap_col):
    """每个因子单独回归；统计量以形成日标记，交由 _history 判断成熟。"""
    if label_end_col in feature_cols:
        raise ValueError("标签结束日期不能作为待融合特征。")
    controls = [ret_col, total_cap_col]
    if regression == "wls":
        controls.append(float_cap_col)
    numeric = list(dict.fromkeys([*feature_cols, *controls]))
    columns = list(dict.fromkeys([*numeric, industry_col]))
    work = d[columns].copy(deep=False)
    work[numeric] = work[numeric].astype(float).replace([np.inf, -np.inf], np.nan)
    common = work[total_cap_col] > 0
    if regression == "wls":
        common &= work[float_cap_col] > 0
    # 保留日期全集；过滤控制变量后仍对各因子分别处理缺失。
    stats = pd.DataFrame(np.nan, index=sorted(d[date_col].unique()), columns=feature_cols)
    subsets = {col: list(dict.fromkeys([col, *controls, industry_col])) for col in feature_cols}
    for date, part in work.loc[common].groupby(d.loc[common, date_col], sort=True):
        for col, use in subsets.items():
            sub = part[use].dropna()
            if len(sub) < min_stocks:
                continue
            a = np.column_stack([np.ones(len(sub)), sub[col], np.log(sub[total_cap_col]),
                                 pd.get_dummies(sub[industry_col], drop_first=True, dtype=float)])
            y = sub[ret_col].to_numpy()
            # WLS 目标函数权重 q=sqrt(float_cap)，最小二乘变换乘 sqrt(q)。
            scale = sub[float_cap_col].to_numpy() ** 0.25 if regression == "wls" else np.ones(len(sub))
            aw, yw = a * scale[:, None], y * scale
            if len(sub) > a.shape[1] and np.linalg.matrix_rank(aw) == a.shape[1]:
                stats.loc[date, col] = np.linalg.lstsq(aw, yw, rcond=None)[0][1]
    return stats, _label_end(d, d[date_col], stats.index, label_end_col, label_lag)


def _fusion_score_weights(score, score_normalization):
    if score_normalization == "positive_simplex":
        score = np.maximum(score, 0)
    denominator = np.abs(score).sum()
    return score / denominator if denominator > 1e-12 else np.ones(len(score)) / len(score)


def _fusion_corr(z, min_stocks, corr_method="pearson", covariance="sample", *, return_moments=False):
    """股票为观测、因子为变量；共同完整样本，不使用 IC 时间协方差。"""
    x = z.dropna()
    if len(x) < max(2, min_stocks):
        return None
    if corr_method == "spearman":
        x = x.rank(method="average")
    sd = x.std(ddof=0)
    if (sd <= 1e-12).any():
        return None
    center = x.mean()
    x = ((x - center) / sd).to_numpy()
    cov = (LedoitWolf().fit(x).covariance_ if covariance == "ledoit_wolf"
           else np.atleast_2d(np.cov(x, rowvar=False, ddof=0)))
    std = np.sqrt(np.diag(cov))
    v = cov / np.outer(std, std)
    corr = (v + v.T) / 2
    return (corr, center, sd) if return_moments else corr
