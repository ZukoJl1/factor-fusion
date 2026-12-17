"""普通截面预处理。"""

import numpy as np
import pandas as pd


def pre_treat(data, feature_cols, date_col="date", code_col="Stkcd",
              rank=False, rank_scale="centered",
              zscore=True,
              outlier="mad", outlier_action="winsor", limits=(0.01, 0.99), multiple=5.0,
              industry_col=None,
              directions=None, min_coverage=0.8,
              neutralize=False, neutral_cols=None):
    """按日期处理特征，返回保留其他列的面板；原始覆盖不足的行不生成信号。"""
    d = data.reset_index(drop=True)
    x = d[feature_cols].astype(float).replace([np.inf, -np.inf], np.nan)
    coverage = x.notna().mean(axis=1)
    valid = (coverage >= min_coverage) & (coverage > 0)
    # 方向可能为零，常数判断仍以原始因子为准。
    usable = x.groupby(d[date_col]).transform("nunique") > 1
    x = x.mul([(directions or {}).get(col, 1) for col in feature_cols], axis=1)
    g = x.groupby(d[date_col])
    if outlier == "quantile":
        lo, hi = [g.transform(lambda s: s.quantile(q)) for q in limits]
    elif outlier in ("mad", "std"):
        center = g.transform("median" if outlier == "mad" else "mean")
        spread = ((x - center).abs().groupby(d[date_col]).transform("median")
                  if outlier == "mad" else g.transform(lambda s: s.std(ddof=0)))
        spread = spread.where(spread > 0, np.inf)
        lo, hi = center - multiple * spread, center + multiple * spread
    if outlier is not None:
        x = x.clip(lo, hi) if outlier_action == "winsor" else x.where((x >= lo) & (x <= hi))
    x = x.where(usable)
    x.loc[~valid] = np.nan
    if rank:
        g = x.groupby(d[date_col])
        x = (g.rank(method="average") - 0.5) / g.transform("count")
        x = {"unit": x, "centered": x - 0.5, "signed": 2 * x - 1}[rank_scale]
    if neutralize:
        exposures = d[neutral_cols or []].astype(float)
        if industry_col is not None:
            exposures = pd.concat([exposures, pd.get_dummies(d[industry_col], drop_first=True, dtype=float)], axis=1)
        exposures.insert(0, "intercept", 1.0)
        if industry_col is not None:
            exposures.loc[d[industry_col].isna()] = np.nan
        control_ok = exposures.notna().all(axis=1)
        for rows in d.groupby(date_col).groups.values():
            for col in feature_cols:
                ok = x.loc[rows, col].notna() & control_ok.loc[rows]
                idx = ok.index[ok]
                a, y = exposures.loc[idx].to_numpy(), x.loc[idx, col].to_numpy()
                x.loc[rows, col] = np.nan
                if len(y) and len(y) > np.linalg.matrix_rank(a):
                    x.loc[idx, col] = y - a @ np.linalg.lstsq(a, y, rcond=None)[0]
    if zscore:
        g = x.groupby(d[date_col])
        sd = g.transform(lambda s: s.std(ddof=0))
        x = (x - g.transform("mean")) / sd.where(sd > 1e-12)
    d[feature_cols] = x
    return d
