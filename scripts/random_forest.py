"""随机森林专用预处理与滚动分类投票。"""

from collections.abc import Mapping as _RFMapping
import warnings as _rf_warnings
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from .common import (
    _normalize_dates,
    _label_end,
    _history,
    _fusion_prepare,
    _fusion_check_history,
)


def _rf_feature_columns(feature_cols):
    if isinstance(feature_cols, (str, set, frozenset, dict)) or feature_cols is None:
        raise ValueError("feature_cols 必须是有固定顺序的非空列名序列。")
    cols = list(feature_cols)
    if not cols or len(set(cols)) != len(cols):
        raise ValueError("feature_cols 必须非空且不能重复。")
    return cols


def _rf_panel_keys(data, date_col, code_col, required):
    """仅校验/返回内部键；原始日期、代码、索引由调用方保留。"""
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique:
        raise ValueError("data 必须是列名唯一的 DataFrame。")
    if date_col == code_col:
        raise ValueError("date_col 和 code_col 必须不同。")
    absent = [c for c in dict.fromkeys([date_col, code_col, *required]) if c not in data]
    if absent:
        raise ValueError(f"缺少输入列：{absent}")
    dates = _normalize_dates(data[date_col], date_col, strict=True)
    codes = data[code_col].astype("string")
    if codes.isna().any() or codes.str.strip().eq("").any():
        raise ValueError(f"{code_col} 不得缺失或为空。")
    keys = pd.DataFrame({"date": dates.to_numpy(), "code": codes.to_numpy()})
    if keys.duplicated().any():
        raise ValueError("规范化后的 (date, code) 不得重复（代码按保留前导零的字符串识别）。")
    return dates, codes


def rf_pre_treat(data, feature_cols, date_col="date", code_col="Stkcd", *,
                 industry_col="industry", total_cap_col="total_cap",
                 neutralize_exempt_cols=()):
    """从原始 panel 独立执行 MAD→同期同行业填补→OLS→平均 rank/N。

    返回新面板，保留原列、索引和行序；不读取收益或标签结束日。
    MAD=0 缩尾到中位数。残差极差 <= 1e-10 * max(abs(回归因变量))
    时视为数值常数，统一为 0。无原始暴露的行最后恢复全 NaN。
    退化回归发出 RuntimeWarning，详情也保存在 attrs['rf_preprocess_diagnostics']。
    豁免列是工程配置；非法行业/市值行即使指定豁免也不生成特征。
    """
    cols = _rf_feature_columns(feature_cols)
    if set(cols) & {date_col, code_col}:
        raise ValueError("日期、代码不能作为待处理特征。")
    if isinstance(neutralize_exempt_cols, str):
        raise ValueError("neutralize_exempt_cols 应为列名序列。")
    exempt = set(neutralize_exempt_cols)
    if exempt - set(cols):
        raise ValueError(f"未知中性化豁免列：{sorted(exempt - set(cols))}")
    dates, codes = _rf_panel_keys(data, date_col, code_col, [*cols, industry_col, total_cap_col])
    d = data.copy(deep=True)
    x = d[cols].reset_index(drop=True).astype(float).replace([np.inf, -np.inf], np.nan)
    all_missing = x.isna().all(axis=1)
    cap = pd.to_numeric(d[total_cap_col].reset_index(drop=True), errors="raise").astype(float)
    industry = d[industry_col].reset_index(drop=True).astype("string")
    industry = industry.mask(industry.str.strip().eq(""))
    control_ok = industry.notna() & np.isfinite(cap) & (cap > 0)
    key = pd.DataFrame({"date": dates.to_numpy(), "code": codes.to_numpy()})
    # 固定截面计算顺序，减少重排行输入造成的浮点误差及残差排序变化。
    ordered = key.sort_values(["date", "code"], kind="mergesort")
    diagnostics = []
    for date, rows in ordered.groupby("date", sort=True).groups.items():
        z = x.loc[rows].copy()
        center = z.median()
        mad = z.sub(center).abs().median()
        z = z.clip(center - 5 * mad, center + 5 * mad, axis=1)
        known_industry = industry.loc[rows].dropna().index
        if len(known_industry):
            means = z.loc[known_industry].groupby(industry.loc[known_industry], sort=False,
                                                 observed=True).transform("mean")
            z = z.fillna(means)
        residual = pd.DataFrame(np.nan, index=z.index, columns=cols)
        controls = pd.get_dummies(industry.loc[rows], drop_first=True, dtype=float)
        valid_control = control_ok.loc[rows]
        for col in cols:
            idx = z.index[z[col].notna() & valid_control]
            y = z.loc[idx, col].to_numpy(dtype=float)
            if not len(y):
                continue
            if col in exempt:
                residual.loc[idx, col] = y
                continue
            a = np.column_stack([np.ones(len(idx)), controls.loc[idx].to_numpy(), np.log(cap.loc[idx])])
            rank = np.linalg.matrix_rank(a)
            if len(y) <= rank:
                item = dict(date=date, feature=col, n_samples=len(y), design_rank=int(rank),
                            reason="n_samples <= design_rank")
                diagnostics.append(item)
                _rf_warnings.warn(f"RF 中性化不可估计：{item}", RuntimeWarning, stacklevel=2)
                continue
            r = y - a @ np.linalg.lstsq(a, y, rcond=None)[0]
            tolerance = 1e-10 * max(float(np.max(np.abs(y))), np.finfo(float).tiny)
            if np.ptp(r) <= tolerance:
                r[:] = 0.0
            residual.loc[idx, col] = r
        ranked = residual.rank(method="average").div(residual.count(), axis=1)
        for col in cols:
            x.loc[rows, col] = ranked[col].to_numpy()
    x.loc[all_missing, cols] = np.nan
    d[cols] = x.to_numpy()  # 位置写回，支持非连续/重复输入索引。
    d.attrs["rf_preprocess_diagnostics"] = diagnostics
    return d


def _rf_label_end(data, date_col="date", label_end_col=None, label_lag=1, *, dates=None):
    """独立调用时校验原始日期。滚动训练复用已经校验和重排索引的形成日。"""
    if dates is None:
        dates = _normalize_dates(data[date_col], date_col, strict=True)
        if label_end_col is None:
            _fusion_check_history(None, 1, 1, label_lag, 1)
    index = pd.Index(sorted(dates.unique()))
    return _label_end(data, dates, index, label_end_col, label_lag, strict=True)


def _rf_tail_labels(returns, tail_fraction=0.30, min_stocks=20):
    """只在有限收益池定义标签；调用方之后才与完整 X 相交。"""
    r = returns if returns.dtype == np.dtype(float) else pd.to_numeric(returns, errors="raise").astype(float)
    r = r.where(np.isfinite(r))
    y = pd.Series(np.nan, index=r.index, dtype=float)
    n = int(r.notna().sum())
    k = int(np.floor(tail_fraction * n))
    if n < min_stocks or k == 0 or r.nunique() <= 1:
        return y
    ranks = r.rank(method="average", ascending=True)
    y.loc[ranks <= k] = 0.0
    y.loc[ranks >= n - k + 1] = 1.0
    return y


def _rf_model_params(model_params, n_features, random_state):
    params = dict(n_estimators=500, max_features=8, min_samples_split=50,
                  min_samples_leaf=10, max_depth=None)
    if model_params is not None:
        if not isinstance(model_params, _RFMapping):
            raise ValueError("model_params 必须为参数字典。")
        unknown = set(model_params) - set(params)
        if unknown:
            raise ValueError(f"未知 model_params：{sorted(unknown)}")
        params.update(model_params)
    for name, value in params.items():
        if name == "max_depth" and value is None:
            continue
        minimum = 2 if name == "min_samples_split" else 1
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} 必须是 >= {minimum} 的整数" + ("或 None。" if name == "max_depth" else "。"))
    if (isinstance(random_state, (bool, np.bool_)) or not isinstance(random_state, (int, np.integer))
            or not 0 <= random_state < 2**32):
        raise ValueError("random_state 必须为 [0, 2**32) 内的整数。")
    return params, min(params["max_features"], n_features)


def _rf_fit_forest(x_train, y_train, model_params=None, random_state=42,
                   compute_importance=True):
    """显式 Bootstrap q=N；每树固定 m 列；树内全部 m 列参与候选分裂。"""
    x = np.asarray(x_train, dtype=float)
    y = np.asarray(y_train)
    if (x.ndim != 2 or not x.shape[0] or not x.shape[1] or y.shape != (len(x),)
            or not np.isfinite(x).all() or not np.isin(y, [0, 1]).all()):
        raise ValueError("森林训练需要非空有限二维 X 及对应的 0/1 标签。")
    if len(np.unique(y)) != 2:
        raise ValueError("总训练集必须包含 0 和 1 两类。")
    params, m = _rf_model_params(model_params, x.shape[1], random_state)
    rng = np.random.default_rng(random_state)  # 每次重训重建局部 RNG。
    trees = []
    importance = np.zeros(x.shape[1]) if compute_importance else None
    for _ in range(params["n_estimators"]):
        rows = rng.integers(0, len(x), size=len(x))
        columns = rng.choice(x.shape[1], size=m, replace=False)
        seed = int(rng.integers(0, np.iinfo(np.int32).max))
        tree = DecisionTreeClassifier(
            criterion="gini", splitter="best", max_features=None,
            min_samples_split=params["min_samples_split"],
            min_samples_leaf=params["min_samples_leaf"], max_depth=params["max_depth"],
            random_state=seed,
        )
        # 一次抽出所需的行和列，保留 Bootstrap 重复行与因子顺序。
        tree.fit(x[np.ix_(rows, columns)], y[rows])
        trees.append(dict(tree=tree, feature_idx=columns))
        if compute_importance:
            importance[columns] += tree.feature_importances_
    if compute_importance:
        importance /= len(trees)
        total = importance.sum()
        if total > 0:
            importance /= total
    return dict(trees=trees, feature_importance=importance, effective_max_features=m)


def _rf_vote_score(model, x_current):
    """返回各树 predict 的正类票数/B；叶节点平票按 sklearn 规则取类别 0。"""
    x = np.asarray(x_current, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or not model["trees"]:
        raise ValueError("预测需要完整有限二维 X 和非空森林。")
    votes = np.zeros(len(x), dtype=float)
    if not len(x):
        return votes
    for item in model["trees"]:
        predicted = item["tree"].predict(x[:, item["feature_idx"]])
        if not np.isin(predicted, [0, 1]).all():
            raise ValueError("单树预测类别必须为 0/1。")
        votes += (predicted == 1)
    return votes / len(model["trees"])


def random_forest_fusion(
    data, feature_cols, ret_col="futret", date_col="date", code_col="Stkcd",
    window=73, min_periods=72, min_stocks=20,
    label_end_col=None, label_lag=1, rebalance_every=12,
    missing_policy="propagate", missing_normalization="sum", *,
    tail_fraction=0.30, min_train_samples=100, model_params=None,
    random_state=42, return_diagnostics=False,
):
    """对显式 rf_pre_treat 后的面板滚动训练分类森林，输出正类硬投票占比。

    window 先截形成期，随后按整期 label_end < t 筛成熟；不会向窗口外补期。
    首次合格即拟合，之后每 rebalance_every 个面板日期重训；到期失败清空模型。
    不完整 X 行保留 NaN；当期收益仅随输出附带，绝不用于预测股票池筛选。
    missing_normalization=sum/l1 仅校验兼容，不参与预测。
    return_diagnostics=True 时额外返回 training_log 和 feature_importance 两张表。
    reused 行中的历史统计引用最近成功拟合时的统计。
    """
    cols = _rf_feature_columns(feature_cols)
    if missing_policy == "ignore":
        raise ValueError("RF 不支持 missing_policy='ignore' 的线性缺失权重归一化；"
                         "请先对原始 panel 调用 rf_pre_treat，再使用 propagate。")
    if label_end_col is not None and label_end_col in cols:
        raise ValueError("label_end_col 不能加入 feature_cols。")
    if len({date_col, code_col, ret_col}) != 3:
        raise ValueError("日期、代码、收益列必须互不相同。")
    if label_end_col is not None and label_end_col in {date_col, code_col, ret_col}:
        raise ValueError("label_end_col 必须与日期、代码、收益列不同。")
    required = [ret_col, *cols] + ([] if label_end_col is None else [label_end_col])
    dates, codes = _rf_panel_keys(data, date_col, code_col, required)
    d = _fusion_prepare(data, cols, date_col, code_col, ret_col,
                        missing_policy, missing_normalization, rf_dates=dates)
    _fusion_check_history(window, min_periods, min_stocks, label_lag, rebalance_every)
    if window is not None and min_periods > window:
        raise ValueError("有限 window 下 min_periods 不得大于 window。")
    if (isinstance(tail_fraction, (bool, np.bool_))
            or not isinstance(tail_fraction, (int, float, np.integer, np.floating))
            or not 0 < tail_fraction < 0.5):
        raise ValueError("tail_fraction 必须属于 (0, 0.5)。")
    if (isinstance(min_train_samples, (bool, np.bool_))
            or not isinstance(min_train_samples, (int, np.integer)) or min_train_samples < 1):
        raise ValueError("min_train_samples 必须为正整数。")
    if not isinstance(return_diagnostics, (bool, np.bool_)):
        raise ValueError("return_diagnostics 必须为布尔值。")
    params, effective_m = _rf_model_params(model_params, len(cols), random_state)
    returns = pd.to_numeric(d[ret_col], errors="raise").astype(float)
    end = _rf_label_end(d, date_col, label_end_col, label_lag, dates=d[date_col])
    x = d[cols].to_numpy(dtype=float)
    complete = np.isfinite(x).all(axis=1)
    # 独立排序键不进入用户面板；不丢字符串代码的前导零。
    keys = pd.DataFrame({"date": d[date_col].to_numpy(), "code": codes.to_numpy()})
    keys = keys.sort_values(["date", "code"], kind="mergesort")
    periods = {}
    for date, part in keys.groupby("date", sort=True):
        rows = part.index.to_numpy()
        labels = _rf_tail_labels(returns.loc[rows], tail_fraction, min_stocks)
        selected = labels.notna().to_numpy() & complete[rows]
        train_rows = rows[selected]
        y = labels.to_numpy()[selected].astype(int)
        enough = len(train_rows) >= min_stocks
        both = enough and bool(y.min() != y.max())
        periods[date] = dict(rows=rows, train_rows=train_rows, y=y, valid=both)
        if return_diagnostics:
            periods[date].update(n_class1=int(y.sum()), single_class=enough and not both)

    sig = np.full(len(d), np.nan)
    model, last_fit_position = None, None
    if return_diagnostics:
        logs, importances = [], []
        log_columns = ["date", "status", "fit_date", "n_candidate_periods", "n_mature_periods",
                       "n_train_periods", "n_train_samples", "n_class0", "n_class1",
                       "max_train_label_end", "n_predictable", "effective_max_features", "reason",
                       "n_unpredictable", "max_features_clipped", "missing_normalization_applicable",
                       "train_dates", "n_rejected_single_class_periods"]
    for position, date in enumerate(end.index):
        rows = periods[date]["rows"]
        predictable = rows[complete[rows]]
        if model is None or position - last_fit_position >= rebalance_every:
            model = None  # 到应重训的日期，旧模型立即失效。
            # end 的索引即完整形成期序列，筛选时无需另建占位表。
            mature = _history(end, end, date, window).index
            valid = [dt for dt in mature if periods[dt]["valid"]]
            n_samples = sum(len(periods[dt]["train_rows"]) for dt in valid)
            # 每个有效期已含两类。达到门槛后再拼接样本，保持日期和代码顺序。
            if len(valid) >= min_periods and n_samples >= min_train_samples:
                train_rows = np.concatenate([periods[dt]["train_rows"] for dt in valid])
                y_train = np.concatenate([periods[dt]["y"] for dt in valid])
                model = _rf_fit_forest(x[train_rows], y_train, params, random_state, return_diagnostics)
                last_fit_position = position

            if return_diagnostics:
                n_single = sum(periods[dt]["single_class"] for dt in mature)
                n_class1 = sum(periods[dt]["n_class1"] for dt in valid)
                stats = dict(
                    fit_date=date if model is not None else None,
                    n_candidate_periods=position if window is None else min(position, window),
                    n_mature_periods=len(mature), n_train_periods=len(valid),
                    n_train_samples=n_samples, n_class0=n_samples - n_class1, n_class1=n_class1,
                    max_train_label_end=end.reindex(valid).max() if valid else np.nan,
                    train_dates=tuple(valid), n_rejected_single_class_periods=int(n_single),
                )
                if model is not None:
                    status, reason = "trained", ""
                    importances.extend(dict(fit_date=date, feature=col, importance=float(value))
                                       for col, value in zip(cols, model["feature_importance"]))
                elif len(mature) < min_periods:
                    status, reason = "insufficient_history", "成熟形成期数不足 min_periods"
                elif len(valid) < min_periods:
                    status = "single_class" if n_single else "insufficient_samples"
                    reason = "最终极端组须满足 min_stocks 且含两类；有效训练期数不足 min_periods"
                else:
                    status, reason = "insufficient_samples", "总训练行数不足 min_train_samples"
        elif return_diagnostics:
            # stats 仍是最近一次成功拟合的统计量，预测数量使用当前截面。
            status, reason = "reused", "沿用最近成功拟合；历史统计对应 fit_date"
        if model is not None and len(predictable):
            sig[predictable] = _rf_vote_score(model, x[predictable])
        if return_diagnostics:
            logs.append(dict(date=date, status=status, **stats, n_predictable=len(predictable),
                             effective_max_features=effective_m, reason=reason,
                             n_unpredictable=len(rows) - len(predictable),
                             max_features_clipped=params["max_features"] > len(cols),
                             missing_normalization_applicable=False))
    # 收益取输入副本的原列，不覆盖为用于标签计算的数值数组。
    result = pd.DataFrame({"date": d[date_col], "Stkcd": d[code_col], "sig": sig, ret_col: d[ret_col]})
    if not return_diagnostics:
        return result
    return result, {
        "training_log": pd.DataFrame(logs, columns=log_columns),
        "feature_importance": pd.DataFrame(importances, columns=["fit_date", "feature", "importance"]),
    }
