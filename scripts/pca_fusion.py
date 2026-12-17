"""截面主成分融合。"""

import numpy as np
import pandas as pd

from .common import (
    _fuse,
    _fusion_prepare,
    _fusion_check_history,
    _fusion_corr,
)


def PCA_weight(data, feature_cols, ret_col="futret", date_col="date", code_col="Stkcd",
               missing_policy="propagate", missing_normalization="sum", *,
               min_stocks=5, pca_tie_tolerance=1e-6, return_weight=False):
    """当期相关矩阵 PC1；收益仅原样附带输出，不参与估计。"""
    _fusion_check_history(None, 1, min_stocks, 1, 1)
    if not np.isfinite(pca_tie_tolerance) or pca_tie_tolerance < 0:
        raise ValueError("pca_tie_tolerance 必须非负且有限。")
    d = _fusion_prepare(data, feature_cols, date_col, code_col, ret_col,
                        missing_policy, missing_normalization)
    weights = pd.DataFrame(np.nan, index=sorted(d[date_col].unique()), columns=feature_cols)
    if return_weight:
        records = []
    for date, part in d.groupby(date_col, sort=True):
        active = part[feature_cols].std(ddof=0).loc[lambda s: s > 1e-12].index.tolist()
        if return_weight:
            row = {"date": date, **dict.fromkeys(feature_cols, 0.0), "EVR1": np.nan,
                   "pca_near_degenerate": False}
        if active:
            z = part[active]
            moments = _fusion_corr(z, min_stocks, return_moments=True)
            if moments is not None:
                v, center, sd = moments
                # d 为独立工作面板。打分与估计载荷使用同一批完整样本的统计量。
                d.loc[part.index, active] = (z - center) / sd
                eigvals, eigvecs = np.linalg.eigh(v)
                u1 = eigvecs[:, -1]
                sign_ref = u1.sum() if abs(u1.sum()) > 1e-12 else u1[np.argmax(np.abs(u1))]
                if sign_ref < 0:
                    u1 = -u1
                weights.loc[date] = 0.0
                weights.loc[date, active] = u1
                if return_weight:
                    row.update(zip(active, u1))
                    row["EVR1"] = eigvals[-1] / eigvals.sum()
                    row["pca_near_degenerate"] = bool(len(active) > 1 and
                        (eigvals[-1] - eigvals[-2]) / max(eigvals[-1], 1e-12) <= pca_tie_tolerance)
            elif return_weight:
                row.update(dict.fromkeys(active, np.nan))
        if return_weight:
            records.append(row)
    out = _fuse(d, feature_cols, weights, date_col, code_col, ret_col,
                missing_policy, missing_normalization, dates=d[date_col])
    if return_weight:
        return out, pd.DataFrame(records, columns=["date", *feature_cols, "EVR1", "pca_near_degenerate"])
    return out
