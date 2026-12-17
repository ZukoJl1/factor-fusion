"""等权、ICIR、最大 ICIR、因子收益率和最大 IC。"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from .common import (
    _normalize_dates,
    _fuse,
    _ic_data,
    _history,
    _fusion_prepare,
    _fusion_check_history,
    _fusion_return_data,
    _fusion_score_weights,
    _fusion_corr,
)


def equal_weight(data, feature_cols, date_col="date", code_col="Stkcd", ret_col="futret",
                 missing_policy="propagate", missing_normalization="sum"):
    """等权融合；missing_policy 选择忽略缺失特征或保留 NaN。"""
    w = pd.Series(1 / len(feature_cols), index=feature_cols)
    return _fuse(data, feature_cols, w, date_col, code_col, ret_col,
                 missing_policy, missing_normalization)


def ICIR_weight(data, feature_cols, ret_col="futret", date_col="date", code_col="Stkcd",
                windows=(52,), window_weights=None, min_periods=20, min_stocks=5,
                label_end_col=None, label_lag=1, ic_kind="spearman", freq="w",
                annualize=True, decay=None, half_life=26, ddof=0, std_floor=1e-8,
                negative="allow_reverse", normalize=False, shrink_to_equal=0.0,
                rebalance_every=1, missing_policy="propagate", missing_normalization="sum"):
    """以各期已经成熟的历史 IC 估计滚动权重，返回 date、Stkcd、sig 与原始收益列。"""
    dates = _normalize_dates(data[date_col], date_col)
    ic, end = _ic_data(data, feature_cols, ret_col, date_col, label_end_col,
                       label_lag, ic_kind, min_stocks, dates=dates)
    weights = pd.DataFrame(np.nan, index=ic.index, columns=feature_cols)
    mix = np.ones(len(windows)) if window_weights is None else np.asarray(window_weights)
    mix = mix / mix.sum()
    annual = np.sqrt({"d": 252, "w": 50, "m": 12, "y": 1}[freq]) if annualize else 1.0
    previous = pd.Series(np.nan, index=feature_cols)
    for i, date in enumerate(ic.index):
        if i % rebalance_every == 0:
            estimates = []
            for window in windows:
                h = _history(ic, end, date, window)
                age = i - 1 - ic.index.get_indexer(h.index)
                a = np.ones(len(h))
                if decay == "exponential":
                    a = 2.0 ** (-age / half_life)
                elif decay == "linear":
                    a = (i if window is None else min(i, window)) - age
                p = h.notna().mul(a, axis=0)
                p = p.div(p.sum(axis=0), axis=1)
                mu = (h * p).sum()
                var = ((h - mu) ** 2 * p).sum() / (1 - ddof * (p ** 2).sum())
                ir = annual * mu / np.sqrt(var).clip(lower=std_floor)
                estimates.append(ir.where(h.count() >= min_periods))
            w = pd.concat(estimates, axis=1).mul(mix, axis=1).sum(axis=1, min_count=len(windows))
            if negative == "clip_zero":
                w = w.clip(lower=0)
            if w.notna().all():
                if normalize:
                    w = w / w.abs().sum() if w.abs().sum() > 0 else w * 0 + 1 / len(w)
                w = (1 - shrink_to_equal) * w + shrink_to_equal / len(w)
            previous = w
        weights.loc[date] = previous
    return _fuse(data, feature_cols, weights, date_col, code_col, ret_col,
                 missing_policy, missing_normalization, dates=dates)


def max_ICIR_weight(data, feature_cols, ret_col="futret", date_col="date", code_col="Stkcd",
                    window=52, min_periods=20, min_stocks=5, label_end_col=None,
                    label_lag=1, ic_kind="spearman", covariance="ledoit_wolf",
                    ridge=1e-8, rebalance_every=1,
                    missing_policy="propagate", missing_normalization="sum"):
    """用历史 IC 均值与 Ledoit–Wolf 协方差求无约束最大 ICIR 权重。"""
    dates = _normalize_dates(data[date_col], date_col)
    ic, end = _ic_data(data, feature_cols, ret_col, date_col, label_end_col,
                       label_lag, ic_kind, min_stocks, dates=dates)
    weights = pd.DataFrame(np.nan, index=ic.index, columns=feature_cols)
    previous = np.full(len(feature_cols), np.nan)
    for i, date in enumerate(ic.index):
        if i % rebalance_every == 0:
            h = _history(ic, end, date, window).dropna()
            previous = np.full(len(feature_cols), np.nan)
            if len(h) >= min_periods:
                mu = h.mean().to_numpy()
                sigma = (LedoitWolf().fit(h.to_numpy()).covariance_
                         if covariance == "ledoit_wolf" else h.cov(ddof=0).to_numpy())
                w = np.linalg.solve(sigma + ridge * np.eye(len(feature_cols)), mu)
                previous = w / np.abs(w).sum() if np.abs(w).sum() > 0 else np.ones(len(w)) / len(w)
        weights.loc[date] = previous
    return _fuse(data, feature_cols, weights, date_col, code_col, ret_col,
                 missing_policy, missing_normalization, dates=dates)


def factor_return_weight(data, feature_cols, ret_col="futret", date_col="date", code_col="Stkcd",
                         window=52, min_periods=20, min_stocks=5, label_end_col=None,
                         label_lag=1, *, industry_col=None, total_cap_col=None, float_cap_col=None,
                         regression="wls", history_weight="mean", half_life=26,
                         score_normalization="positive_simplex", rebalance_every=1,
                         missing_policy="propagate", missing_normalization="sum"):
    """历史单因子回归斜率加权；统一返回 date、Stkcd、sig、ret_col。"""
    _fusion_check_history(window, min_periods, min_stocks, label_lag, rebalance_every)
    if regression not in ("wls", "ols") or history_weight not in ("mean", "half_life"):
        raise ValueError("regression 使用 wls/ols，history_weight 使用 mean/half_life。")
    if score_normalization not in ("positive_simplex", "signed_l1"):
        raise ValueError("score_normalization 使用 positive_simplex/signed_l1；signed_sum 已移除。")
    if not np.isfinite(half_life) or half_life <= 0:
        raise ValueError("half_life 必须为正有限数。")
    required = [industry_col, total_cap_col] + ([float_cap_col] if regression == "wls" else [])
    if any(col is None or col not in data.columns for col in required):
        raise ValueError("请指定已合并的行业、总市值列；WLS 还需要流通市值列。")
    d = _fusion_prepare(data, feature_cols, date_col, code_col, ret_col,
                        missing_policy, missing_normalization)
    stats, end = _fusion_return_data(d, feature_cols, date_col, ret_col, label_end_col,
                                     label_lag, min_stocks, regression,
                                     industry_col, total_cap_col, float_cap_col)
    weights = pd.DataFrame(np.nan, index=stats.index, columns=feature_cols)
    previous = np.full(len(feature_cols), np.nan)
    for i, date in enumerate(stats.index):
        if i % rebalance_every == 0:
            previous = np.full(len(feature_cols), np.nan)
            h = _history(stats, end, date, window).dropna()
            if len(h) >= min_periods:
                if history_weight == "half_life":
                    age = i - 1 - stats.index.get_indexer(h.index)
                    # 相对最近可用期计算，避免很久无新标签时整体下溢。
                    time_w = 2.0 ** (-(age - age.min()) / half_life)
                    score = np.average(h.to_numpy(), axis=0, weights=time_w)
                else:
                    score = h.mean().to_numpy()
                previous = _fusion_score_weights(score, score_normalization)
        weights.loc[date] = previous
    return _fuse(d, feature_cols, weights, date_col, code_col, ret_col,
                 missing_policy, missing_normalization, dates=d[date_col])


def max_IC_weight(data, feature_cols, ret_col="futret", date_col="date", code_col="Stkcd",
                  window=52, min_periods=20, min_stocks=5, label_end_col=None,
                  label_lag=1, ic_kind="spearman", covariance="ledoit_wolf",
                  ridge=1e-8, rebalance_every=1,
                  missing_policy="propagate", missing_normalization="sum", *,
                  corr_method="pearson", nominal_weight_cap=1):
    """历史平均 IC / 当期暴露相关风险；公共参数与 max_ICIR_weight 相同。"""
    _fusion_check_history(window, min_periods, min_stocks, label_lag, rebalance_every)
    if (ic_kind not in ("pearson", "spearman") or corr_method not in ("pearson", "spearman")
            or covariance not in ("ledoit_wolf", "sample")):
        raise ValueError("相关类型使用 pearson/spearman，covariance 使用 ledoit_wolf/sample。")
    if not 0 < nominal_weight_cap <= 1 or not np.isfinite(ridge) or ridge < 0:
        raise ValueError("nominal_weight_cap 属于 (0, 1]，ridge 必须非负且有限。")
    if label_end_col in feature_cols:
        raise ValueError("标签结束日期不能作为待融合特征。")
    d = _fusion_prepare(data, feature_cols, date_col, code_col, ret_col,
                        missing_policy, missing_normalization)
    ic, end = _ic_data(d, feature_cols, ret_col, date_col, label_end_col,
                       label_lag, ic_kind, min_stocks, dates=d[date_col])
    weights = pd.DataFrame(np.nan, index=ic.index, columns=feature_cols)
    previous = np.full(len(feature_cols), np.nan)
    k = len(feature_cols)
    for i, (date, part) in enumerate(d.groupby(date_col, sort=True)):
        if i % rebalance_every == 0:
            previous = np.full(k, np.nan)
            h = _history(ic, end, date, window).dropna()
            if len(h) >= min_periods:
                mu = h.mean().to_numpy()
                w = np.ones(k) / k
                if k == 1 or mu.max() <= 0:
                    previous = w
                else:
                    v = _fusion_corr(part[feature_cols], min_stocks, corr_method, covariance)
                    if v is not None:
                        eigvals, eigvecs = np.linalg.eigh(v)
                        v = (eigvecs * np.maximum(eigvals, 0)) @ eigvecs.T + ridge * np.eye(k)
                        cap = max(nominal_weight_cap, 1 / k)
                        result = minimize(lambda wt: -(wt @ mu) / np.sqrt(max(wt @ v @ wt, 1e-12)),
                                          w, method="SLSQP", bounds=[(0, cap)] * k,
                                          constraints={"type": "eq", "fun": lambda wt: wt.sum() - 1},
                                          options={"ftol": 1e-9, "maxiter": 1000})
                        candidate = result.x
                        if (result.success and np.isfinite(candidate).all()
                                and abs(candidate.sum() - 1) <= 1e-8
                                and candidate.min() >= -1e-8 and candidate.max() <= cap + 1e-8):
                            previous = np.clip(candidate, 0, cap)
                            previous /= previous.sum()
        weights.loc[date] = previous
    return _fuse(d, feature_cols, weights, date_col, code_col, ret_col,
                 missing_policy, missing_normalization, dates=d[date_col])
