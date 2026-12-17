"""随机森林合成数据验收，覆盖标签成熟、投票定义及滚动重训。"""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.tree import DecisionTreeClassifier

from scripts import common, random_forest
from scripts.common import _fusion_check_history, _fusion_prepare, _history
from scripts.random_forest import (
    _rf_fit_forest, _rf_label_end, _rf_tail_labels, _rf_vote_score,
    random_forest_fusion, rf_pre_treat,
)


def _rf_test_panel(n_dates=14, n_stocks=20, seed=20261027):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-01-01", periods=n_dates + 1, freq="MS").strftime("%Y%m%d")
    frames = []
    for i, date in enumerate(dates[:-1]):
        x = rng.normal(size=(n_stocks, 3))
        frames.append(pd.DataFrame({
            "date": date, "Stkcd": [f"{j:06d}" for j in range(n_stocks)],
            "f1": x[:, 0], "f2": x[:, 1], "f3": x[:, 2],
            "industry": np.where(np.arange(n_stocks) % 2, "A", "B"),
            "total_cap": np.exp(rng.normal(10, .8, n_stocks)),
            "futret": x[:, 0] - .6 * x[:, 1] + rng.normal(0, .1, n_stocks),
            "label_end": dates[i + 1],
        }))
    return pd.concat(frames, ignore_index=True)


def _rf_test_options(**overrides):
    result = dict(window=5, min_periods=2, min_stocks=2, min_train_samples=8,
                  rebalance_every=3, label_end_col="label_end", random_state=17,
                  model_params=dict(n_estimators=7, max_features=2,
                                    min_samples_split=2, min_samples_leaf=1, max_depth=4))
    result.update(overrides)
    return result


def _rf_expect_value_error(call, contains=None):
    try:
        call()
    except ValueError as exc:
        if contains is not None:
            assert contains in str(exc), str(exc)
        return
    raise AssertionError("预期 ValueError")


class RandomForestTests(unittest.TestCase):
    def test_labels(self):
        y = _rf_tail_labels(pd.Series(np.arange(10)), min_stocks=2)
        np.testing.assert_equal(y.to_numpy(), [0, 0, 0, np.nan, np.nan, np.nan, np.nan, 1, 1, 1])
        # 平均秩的边界并列整体入选/排除，不拆散同收益股票。
        tied = _rf_tail_labels(pd.Series([0, 1, 1, 1, 2, 3, 4, 5, 5, 5]), min_stocks=2)
        assert (tied == 0).sum() == 4 and (tied == 1).sum() == 3
        assert _rf_tail_labels(pd.Series([1] * 10), min_stocks=2).isna().all()
        assert _rf_tail_labels(pd.Series([1, 2, 3]), min_stocks=2).isna().all()
        assert _rf_tail_labels(pd.Series(range(10)), min_stocks=11).isna().all()
        r = pd.Series([*range(10), np.nan, np.inf, -np.inf])
        pd.testing.assert_series_equal(_rf_tail_labels(r, min_stocks=2).iloc[:10], y)
        assert _rf_tail_labels(r, min_stocks=2).iloc[10:].isna().all()

    def test_label_before_x_and_prediction_pool(self):
        from unittest.mock import patch
        p = _rf_test_panel(n_dates=5, n_stocks=10)
        p["futret"] = np.tile(np.arange(10, dtype=float), 5)
        p["f1"] = np.tile(np.arange(10, dtype=float), 5)  # 可检查的股票身份。
        p.loc[p.Stkcd.isin(["000000", "000001"]), "f2"] = np.nan
        recorded = []
        original_fit = _rf_fit_forest

        def fit(x, y, *args, **kwargs):
            recorded.append((x.copy(), y.copy()))
            return original_fit(x, y, *args, **kwargs)

        with patch.dict(vars(random_forest), {"_rf_fit_forest": fit}):
            result, diag = random_forest_fusion(p, ["f1", "f2"], **_rf_test_options(), return_diagnostics=True)
        assert recorded
        for x, y in recorded:
            assert set(x[:, 0]) == {2., 7., 8., 9.}  # 若先删 X 再排名，会选入股票 3。
            np.testing.assert_array_equal(y, (x[:, 0] >= 7).astype(int))
        last = result.loc[result.date == result.date.max()]
        assert last.loc[last.Stkcd.isin(["000002", "000003", "000004", "000005", "000006", "000007", "000008", "000009"]), "sig"].notna().all()
        p.loc[p.date == p.date.max(), "futret"] = np.nan
        changed = random_forest_fusion(p, ["f1", "f2"], **_rf_test_options())
        pd.testing.assert_series_equal(result.sig, changed.sig)
        assert changed.loc[changed.date == changed.date.max(), "futret"].isna().all()

    def test_output_and_immutability(self):
        p = _rf_test_panel().sample(frac=1, random_state=8)
        p.index = np.arange(len(p)) * 7 + 101
        original = p.copy(deep=True)
        treated = rf_pre_treat(p, ["f1", "f2", "f3"])
        before = treated.copy(deep=True)
        result = random_forest_fusion(treated, ["f1", "f2", "f3"], **_rf_test_options())
        assert result.columns.tolist() == ["date", "Stkcd", "sig", "futret"]
        pd.testing.assert_frame_equal(result.drop(columns="sig"), p[["date", "Stkcd", "futret"]].reset_index(drop=True))
        pd.testing.assert_frame_equal(p, original)
        pd.testing.assert_frame_equal(treated, before)
        pd.testing.assert_index_equal(treated.index, p.index)
        pd.testing.assert_frame_equal(treated.drop(columns=["f1", "f2", "f3"]), p.drop(columns=["f1", "f2", "f3"]), check_flags=False)
        custom = treated.rename(columns={"date": "dt", "Stkcd": "code", "futret": "forward_ret"})
        custom["forward_ret"] = custom.forward_ret.map(str)
        out = random_forest_fusion(custom, ["f1", "f2", "f3"], ret_col="forward_ret", date_col="dt", code_col="code", **_rf_test_options())
        pd.testing.assert_series_equal(out.sig, result.sig)
        pd.testing.assert_series_equal(out.forward_ret, custom.forward_ret.reset_index(drop=True))
        assert out.columns.tolist() == ["date", "Stkcd", "sig", "forward_ret"]
        # 重复行索引不是重复股票键：位置写回应正常。
        duplicate_index = p.copy()
        duplicate_index.index = [0] * len(p)
        np.testing.assert_allclose(rf_pre_treat(duplicate_index, ["f1", "f2"])[["f1", "f2"]],
                                   rf_pre_treat(p, ["f1", "f2"])[["f1", "f2"]], equal_nan=True)

    def test_empty(self):
        p = _rf_test_panel().iloc[:0]
        out, diag = random_forest_fusion(p, ["f1", "f2"], return_diagnostics=True)
        assert out.empty and out.columns.tolist() == ["date", "Stkcd", "sig", "futret"]
        assert diag["training_log"].empty and diag["feature_importance"].empty
        assert rf_pre_treat(p, ["f1", "f2"]).empty
        out = random_forest_fusion(p, ["f1"], label_end_col="label_end")
        assert out.empty

    def test_invalid_inputs(self):
        p = _rf_test_panel(n_dates=3)
        call = lambda data=p, cols=["f1", "f2"], **kw: random_forest_fusion(data, cols, **_rf_test_options(**kw))
        for cols in ([], ["f1", "f1"], ["futret"], ["date"], ["Stkcd"], ["label_end"], ["absent"]):
            _rf_expect_value_error(lambda: call(cols=cols))
        for key, value in [("window", 0), ("min_periods", 0), ("min_periods", 6), ("min_stocks", True),
                           ("label_lag", 0), ("rebalance_every", 0), ("min_train_samples", 0),
                           ("min_train_samples", 2.5), ("tail_fraction", 0), ("tail_fraction", .5),
                           ("tail_fraction", np.nan), ("tail_fraction", True), ("random_state", None),
                           ("random_state", -1), ("random_state", 2**32), ("missing_policy", "bad"),
                           ("missing_normalization", "bad"), ("return_diagnostics", 1)]:
            _rf_expect_value_error(lambda: call(**{key: value}))
        for params in [{"n_estimator": 5}, {"n_estimators": 0}, {"max_features": "sqrt"},
                       {"max_features": 0}, {"min_samples_split": 1}, {"min_samples_leaf": .1},
                       {"max_depth": 0}, {"n_estimators": True}, []]:
            _rf_expect_value_error(lambda: call(model_params=params))
        _rf_expect_value_error(lambda: call(missing_policy="ignore"), "rf_pre_treat")
        _rf_expect_value_error(lambda: call(p.drop(columns="label_end")))
        _rf_expect_value_error(lambda: call(p.drop(columns="futret")))
        _rf_expect_value_error(lambda: call(p.assign(futret="invalid")))
        _rf_expect_value_error(lambda: call(pd.concat([p, p.iloc[[0]]])))
        for col, value in [("date", None), ("date", "20200230"), ("date", "bad"),
                           ("Stkcd", None), ("Stkcd", ""), ("label_end", "20201301"),
                           ("label_end", "None"), ("label_end", "NaT"), ("label_end", "20090101")]:
            _rf_expect_value_error(lambda: call(p.assign(**{col: value})))
        _rf_expect_value_error(lambda: call(p.assign(label_end=p.date)))
        _rf_expect_value_error(lambda: rf_pre_treat(p, ["f1"], neutralize_exempt_cols=["wrong"]))
        # 不同日期表示规范化后撞键；数值/字符串同一代码也不能静默形成两行。
        two = pd.concat([p.iloc[[0]], p.iloc[[0]]], ignore_index=True)
        two["date"] = pd.Series([20100101, pd.Timestamp("2010-01-01")], dtype=object)
        _rf_expect_value_error(lambda: call(two))
        two["Stkcd"] = pd.Series([1, "1"], dtype=object)
        _rf_expect_value_error(lambda: call(two))

    def test_date_compatibility(self):
        p = _rf_test_panel(n_dates=6)
        base = random_forest_fusion(p, ["f1", "f2"], **_rf_test_options())
        for cast in (lambda s: s.astype(int), lambda s: s.astype(float),
                     lambda s: pd.to_datetime(s), lambda s: pd.to_datetime(s).dt.date,
                     lambda s: pd.to_datetime(s).dt.strftime("%Y-%m-%d")):
            mixed = p.copy()
            mixed["date"] = cast(p.date)
            mixed["label_end"] = cast(p.label_end)
            pd.testing.assert_frame_equal(random_forest_fusion(mixed, ["f1", "f2"], **_rf_test_options()), base)
        for missing in (None, np.nan, pd.NaT, pd.NA, ""):
            ends = p.copy()
            ends["label_end"] = ends.label_end.astype(object)
            ends.loc[0, "label_end"] = missing
            end = _rf_label_end(ends, label_end_col="label_end")
            assert pd.isna(end.iloc[0])
            random_forest_fusion(ends, ["f1", "f2"], **_rf_test_options())
        mixed = p.copy()
        mixed["date"] = mixed.date.astype(object)
        mixed.loc[0, "date"] = 20100101
        mixed.loc[1, "date"] = pd.Timestamp("2010-01-01")
        pd.testing.assert_frame_equal(random_forest_fusion(mixed, ["f1", "f2"], **_rf_test_options()), base)

    def test_preprocessing_math(self):
        p = pd.DataFrame({"date": ["20200101"] * 8, "Stkcd": [f"{i:06d}" for i in range(8)],
                          "industry": ["A"] * 4 + ["B"] * 4, "total_cap": [1.] * 8,
                          "f1": [0, 2, np.nan, 100, 10, 12, 14, 16], "f2": [1.] * 8})
        # f1: median=12, MAD=4 -> 100 截至32；A行业填11⅓；
        # 行业去均值残差 [-11⅓,-9⅓,0,20⅔,-3,-1,1,3]，再 rank/N。
        got = rf_pre_treat(p, ["f1", "f2"])
        np.testing.assert_allclose(got.f1, np.array([1, 2, 5, 8, 3, 4, 6, 7]) / 8)
        np.testing.assert_allclose(got.f2, np.full(8, 4.5 / 8))
        exempt = rf_pre_treat(p, ["f1", "f2"], neutralize_exempt_cols=["f1"])
        np.testing.assert_allclose(exempt.f1, np.array([1, 2, 4, 8, 3, 5, 6, 7]) / 8)
        # 独立投影手算：f1 是线性 log(cap) + 已知正交残差，MAD 不触发。
        q = p.copy()
        q["industry"] = "A"
        logcap = np.arange(8, dtype=float)
        residual = np.array([1, -2, 4, -5, 7, -3, -10, 8], dtype=float)
        assert residual.sum() == 0 and residual @ logcap == 0
        q["total_cap"] = np.exp(logcap)
        q["f1"] = 2 + 3 * logcap + .05 * residual
        out = rf_pre_treat(q, ["f1", "f2"])
        np.testing.assert_allclose(out.f1, np.array([5, 4, 6, 2, 7, 3, 1, 8]) / 8)
        q["f1"] = logcap
        np.testing.assert_allclose(rf_pre_treat(q, ["f1", "f2"]).f1, 4.5 / 8)

    def test_preprocessing_boundaries(self):
        import warnings
        p = _rf_test_panel(n_dates=2, n_stocks=20)
        p["f1"] = np.tile([0.] * 16 + [1, 2, 3, 100], 2)
        np.testing.assert_allclose(rf_pre_treat(p, ["f1", "f2"]).f1, 10.5 / 20)
        p.loc[p.date == p.date.max(), "industry"] = "C"  # 每期独立编码行业。
        p.loc[0, ["f1", "f2"]] = np.nan
        p.loc[1, "total_cap"] = 0
        p.loc[2, "total_cap"] = np.inf
        p.loc[3, "total_cap"] = -2
        p.loc[4, "industry"] = None
        p.loc[5, "total_cap"] = np.nan
        got = rf_pre_treat(p, ["f1", "f2"])
        assert got.loc[:5, ["f1", "f2"]].isna().all().all()
        assert got.loc[20:, ["f1", "f2"]].notna().all().all()
        # 同行业全缺失，不跨行业填；各因子用自己的有限残差数 N。
        q = _rf_test_panel(n_dates=1, n_stocks=20)
        q.loc[q.industry == "A", "f1"] = np.nan
        q["absent"] = np.nan
        out = rf_pre_treat(q, ["f1", "f2", "absent"])
        assert out.loc[q.industry == "A", "f1"].isna().all()
        assert out.absent.isna().all()
        np.testing.assert_allclose(np.sort(out.f1.dropna()), np.arange(1, 11) / 10)
        # 不足回归自由度必须明确提示，不能输出过拟合的残差噪声。
        tiny = q.iloc[:2].copy()
        tiny["f1"] = [1., 2.]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = rf_pre_treat(tiny, ["f1"])
        assert out.f1.isna().all() and any(issubclass(w.category, RuntimeWarning) for w in caught)
        assert out.attrs["rf_preprocess_diagnostics"][0]["reason"] == "n_samples <= design_rank"
        assert rf_pre_treat(q.assign(industry=None), ["f1", "f2"])[["f1", "f2"]].isna().all().all()
        assert rf_pre_treat(q.assign(f1=np.nan, f2=np.nan), ["f1", "f2"])[["f1", "f2"]].isna().all().all()

    def test_preprocessing_causality(self):
        p = _rf_test_panel()
        cols = ["f1", "f2", "f3"]
        t = sorted(p.date.unique())[6]
        a = rf_pre_treat(p, cols)
        changed = p.copy()
        changed["futret"] = 999
        changed["label_end"] = None
        changed.loc[p.date > t, cols] = changed.loc[p.date > t, cols] * -1e6
        b = rf_pre_treat(changed, cols)
        np.testing.assert_array_equal(a.loc[p.date <= t, cols], b.loc[p.date <= t, cols])
        prefix = rf_pre_treat(p.loc[p.date <= t], cols)
        np.testing.assert_array_equal(a.loc[p.date <= t, cols], prefix[cols])
        # 输入重排后先按股票键对齐：预处理与随后森林都应一致。
        shuffled = rf_pre_treat(p.sample(frac=1, random_state=11), cols).sort_values(["date", "Stkcd"])
        np.testing.assert_array_equal(a[cols], shuffled[cols])

    def test_bootstrap_fixed_columns(self):
        from unittest.mock import patch
        x = np.arange(60, dtype=float).reshape(20, 3)
        y = np.arange(20) % 2
        actual_tree = DecisionTreeClassifier
        fitted = []

        def make_tree(**kwargs):
            tree = actual_tree(**kwargs)
            fit = tree.fit

            def record(xx, yy):
                fitted.append((xx.copy(), yy.copy(), kwargs))
                return fit(xx, yy)

            tree.fit = record
            return tree

        params = dict(n_estimators=5, max_features=2, min_samples_split=2, min_samples_leaf=1)
        with patch.dict(vars(random_forest), {"DecisionTreeClassifier": make_tree}):
            model = _rf_fit_forest(x, y, params, 9)
        assert len(fitted) == 5
        duplicates = False
        manual = np.zeros(len(x))
        for (xx, yy, kwargs), item in zip(fitted, model["trees"]):
            columns = item["feature_idx"]
            assert len(columns) == len(set(columns)) == 2
            assert kwargs["criterion"] == "gini" and kwargs["splitter"] == "best" and kwargs["max_features"] is None
            row_id = (xx[:, 0] - columns[0]).astype(int) // 3
            assert len(row_id) == len(x)
            duplicates |= len(np.unique(row_id)) < len(x)
            np.testing.assert_array_equal(xx, x[row_id][:, columns])
            np.testing.assert_array_equal(yy, y[row_id])
            manual += item["tree"].predict(x[:, columns])
        assert duplicates
        np.testing.assert_array_equal(_rf_vote_score(model, x), manual / len(fitted))

    def test_hard_votes_and_ties(self):
        class FixedVote:
            def __init__(self, vote, expected):
                self.vote, self.expected = vote, expected

            def predict(self, x):
                np.testing.assert_array_equal(x, self.expected)
                return np.full(len(x), self.vote)

            def predict_proba(self, x):
                raise AssertionError("不得调用 predict_proba")

        x = np.array([[10., 20., 30.], [40., 50., 60.]])
        trees = [dict(tree=FixedVote(v, x[:, [i % 3]]), feature_idx=np.array([i % 3]))
                 for i, v in enumerate([1, 0, 1, 0, 1])]
        np.testing.assert_array_equal(_rf_vote_score(dict(trees=trees), x), [0.6, 0.6])
        # 一个叶子的两棵真实树：类别票均值=.5，而叶子概率均值=.55。
        a = DecisionTreeClassifier().fit(np.zeros((10, 1)), [1] * 7 + [0] * 3)
        b = DecisionTreeClassifier().fit(np.zeros((10, 1)), [1] * 4 + [0] * 6)
        model = dict(trees=[dict(tree=t, feature_idx=np.array([0])) for t in [a, b]])
        xx = np.zeros((1, 1))
        assert _rf_vote_score(model, xx)[0] == .5
        np.testing.assert_allclose(np.mean([t.predict_proba(xx)[0, 1] for t in [a, b]]), .55)
        tie = DecisionTreeClassifier().fit(np.zeros((2, 1)), [0, 1])
        assert tie.predict(xx)[0] == 0
        # Bootstrap 单树可能只有一个类别，仍保留其类别投票。
        model = _rf_fit_forest(np.array([[0.], [1.]]), np.array([0, 1]),
                               dict(n_estimators=30, max_features=1, min_samples_split=2, min_samples_leaf=1), 5)
        assert any(len(v["tree"].classes_) == 1 for v in model["trees"])
        votes = _rf_vote_score(model, np.array([[0.], [1.]]))
        assert np.isfinite(votes).all()
        bad = dict(trees=[dict(tree=FixedVote(2, x[:, [0]]), feature_idx=np.array([0]))])
        _rf_expect_value_error(lambda: _rf_vote_score(bad, x))

    def test_importance_and_missing_interface(self):
        p = _rf_test_panel()
        cols = ["f1", "f2", "f3"]
        opts = _rf_test_options()
        a, diag = random_forest_fusion(p, cols, **opts, return_diagnostics=True)
        b = random_forest_fusion(p, cols, **opts, missing_normalization="l1")
        pd.testing.assert_frame_equal(a, b)
        im = diag["feature_importance"]
        assert set(im.feature) == set(cols) and (im.importance >= 0).all()
        np.testing.assert_allclose(im.groupby("fit_date").importance.sum(), 1)
        x = p[cols].to_numpy()
        model = _rf_fit_forest(x, (p.futret > 0).astype(int), opts["model_params"], 17)
        expected = np.zeros(3)
        for item in model["trees"]:
            expected[item["feature_idx"]] += item["tree"].feature_importances_
        expected /= expected.sum()
        np.testing.assert_allclose(model["feature_importance"], expected)
        old_score = _rf_vote_score(model, x)
        model["feature_importance"][:] = [1., 0., 0.]
        np.testing.assert_array_equal(_rf_vote_score(model, x), old_score)
        constant = p.assign(f1=1., f2=1., f3=1.)
        out, diag = random_forest_fusion(constant, cols, **opts, return_diagnostics=True)
        assert (diag["feature_importance"].importance == 0).all()
        assert out.sig.notna().any()
        opts["model_params"] = dict(opts["model_params"], max_features=8)
        _, diag = random_forest_fusion(p, cols, **opts, return_diagnostics=True)
        assert (diag["training_log"].effective_max_features == 3).all()
        assert diag["training_log"].max_features_clipped.all()
        assert not diag["training_log"].missing_normalization_applicable.any()

    def test_maturity_and_window(self):
        p = _rf_test_panel(n_dates=8, n_stocks=10)
        dates = sorted(p.date.unique())
        frame = pd.DataFrame({"placeholder": 1}, index=dates)
        end = _rf_label_end(p, label_end_col="label_end")
        assert list(_history(frame, end, dates[5], 3).index) == dates[2:4]
        # 股票同时缺收益/X/结束日，也必须使整期不成熟。
        p.loc[p.index[p.date == dates[2]][0], ["label_end", "futret", "f1", "f2"]] = [None, np.nan, np.nan, np.nan]
        end = _rf_label_end(p, label_end_col="label_end")
        assert pd.isna(end.loc[dates[2]])
        assert list(_history(frame, end, dates[5], 3).index) == [dates[3]]
        _, diag = random_forest_fusion(p, ["f1", "f2"], **_rf_test_options(window=3, rebalance_every=1), return_diagnostics=True)
        log = diag["training_log"].set_index("date")
        assert log.loc[dates[5], "n_candidate_periods"] == 3
        assert log.loc[dates[5], "n_mature_periods"] == 1
        assert dates[1] not in log.loc[dates[5], "train_dates"]  # 不向窗口外补期。
        # 同期结束日取全部行的最晚日期；等于 t 时不成熟。
        q = _rf_test_panel(n_dates=8, n_stocks=10)
        q.loc[0, "label_end"] = dates[5]
        end = _rf_label_end(q, label_end_col="label_end")
        assert end.iloc[0] == dates[5]
        assert dates[0] not in _history(frame, end, dates[5], None).index
        assert dates[0] in _history(frame, end, dates[6], None).index

    def test_monthly_72_periods(self):
        import inspect
        signature = inspect.signature(random_forest_fusion).parameters
        assert signature["window"].default == 73 and signature["min_periods"].default == 72
        assert signature["rebalance_every"].default == 12 and signature["label_lag"].default == 1
        p = _rf_test_panel(n_dates=75, n_stocks=40)
        dates = sorted(p.date.unique())
        small = dict(n_estimators=3, max_features=2, min_samples_split=4, min_samples_leaf=2)
        out, diag = random_forest_fusion(p, ["f1", "f2"], model_params=small, return_diagnostics=True)
        log = diag["training_log"].set_index("date")
        assert (log.loc[dates[:73], "status"] == "insufficient_history").all()
        assert log.loc[dates[73], "status"] == "trained"
        assert log.loc[dates[73], "n_mature_periods"] == log.loc[dates[73], "n_train_periods"] == 72
        assert log.loc[dates[73], "n_train_samples"] == 72 * 24
        assert out.loc[out.date == dates[73], "sig"].notna().all()
        out72, diag72 = random_forest_fusion(p, ["f1", "f2"], window=72, model_params=small, return_diagnostics=True)
        assert diag72["training_log"].n_mature_periods.max() == 71 and out72.sig.isna().all()

    def test_no_lookahead_and_prefix(self):
        p = _rf_test_panel()
        cols = ["f1", "f2", "f3"]
        t = sorted(p.date.unique())[8]
        for timing in ({"label_end_col": "label_end"}, {"label_end_col": None}, {"label_end_col": None, "label_lag": 2}):
            opts = _rf_test_options(**timing)
            a = random_forest_fusion(p, cols, **opts)
            changed = p.copy()
            # 对当前 t 尚未成熟的收益扰动，以及未来特征扰动。
            changed.loc[p.label_end >= t, "futret"] = np.arange((p.label_end >= t).sum()) * -100.
            changed.loc[p.date > t, cols] = -1000 * changed.loc[p.date > t, cols]
            b = random_forest_fusion(changed, cols, **opts)
            pd.testing.assert_frame_equal(a.loc[a.date <= t, ["date", "Stkcd", "sig"]],
                                          b.loc[b.date <= t, ["date", "Stkcd", "sig"]])
            prefix = random_forest_fusion(p.loc[p.date <= t], cols, **opts)
            pd.testing.assert_frame_equal(a.loc[a.date <= t].reset_index(drop=True), prefix)
            current = p.copy()
            current.loc[p.date == t, "futret"] = np.nan
            c = random_forest_fusion(current, cols, **opts)
            pd.testing.assert_series_equal(a.loc[a.date == t, "sig"], c.loc[c.date == t, "sig"])
        # 整条 raw panel → treated_rf → RF 流程的截止日不变性。
        a = random_forest_fusion(rf_pre_treat(p, cols), cols, **_rf_test_options())
        b = random_forest_fusion(rf_pre_treat(changed, cols), cols, **_rf_test_options())
        pd.testing.assert_frame_equal(a.loc[a.date <= t, ["date", "Stkcd", "sig"]],
                                      b.loc[b.date <= t, ["date", "Stkcd", "sig"]])

    def test_retraining_and_reuse(self):
        p = _rf_test_panel()
        dates = sorted(p.date.unique())
        p.loc[p.date.isin(dates[3:5]), "futret"] = 1.
        out, diag = random_forest_fusion(p, ["f1", "f2"], **_rf_test_options(window=3), return_diagnostics=True)
        log = diag["training_log"].set_index("date")
        assert log.loc[dates[3], "status"] == "trained"  # 第一次合格即训练。
        assert (log.loc[dates[4:6], "status"] == "reused").all()
        assert log.loc[dates[6], "status"] == log.loc[dates[7], "status"] == "insufficient_samples"
        assert out.loc[out.date.isin(dates[6:8]), "sig"].isna().all()  # 到期失败清空。
        assert log.loc[dates[8], "status"] == "trained"  # 逐期重试；新间隔从这里计。
        assert (log.loc[dates[9:11], "status"] == "reused").all()
        assert log.loc[dates[11], "status"] == "trained"
        for field in ["fit_date", "n_train_samples", "n_train_periods", "n_mature_periods", "max_train_label_end", "train_dates"]:
            assert log.loc[dates[4], field] == log.loc[dates[3], field]
        assert pd.isna(log.loc[dates[6], "fit_date"])
        success = log.loc[log.status.isin(["trained", "reused"])]
        assert (success.max_train_label_end < success.index).all()
        # 扩展窗口和每期重训也可用。
        out, diag = random_forest_fusion(_rf_test_panel(), ["f1", "f2"],
                                        **_rf_test_options(window=None, rebalance_every=1), return_diagnostics=True)
        assert (diag["training_log"].status.iloc[3:] == "trained").all()

    def test_invalid_training_and_nan_rows(self):
        p = _rf_test_panel()
        cases = [p.assign(futret=np.nan), p.assign(futret=1.), p.assign(f1=np.nan)]
        for q in cases:
            out, diag = random_forest_fusion(q, ["f1", "f2"], **_rf_test_options(), return_diagnostics=True)
            assert out.sig.isna().all() and diag["feature_importance"].empty
            assert diag["training_log"].reason.str.len().gt(0).all()
        q = p.copy()
        q["futret"] = np.tile(np.arange(20), len(q) // 20)
        q.loc[q.futret < 14, "f1"] = np.nan  # 只剩正类完整 X。
        out, diag = random_forest_fusion(q, ["f1", "f2"], **_rf_test_options(), return_diagnostics=True)
        assert out.sig.isna().all() and (diag["training_log"].status == "single_class").any()
        out, diag = random_forest_fusion(p, ["f1", "f2"], **_rf_test_options(min_train_samples=100000), return_diagnostics=True)
        assert out.sig.isna().all() and (diag["training_log"].status == "insufficient_samples").any()
        last = p.index[p.date == p.date.max()]
        p.loc[last[0], "f1"] = np.nan
        p.loc[last[1], "f2"] = np.inf
        p.loc[last[2], ["f1", "f2"]] = np.nan
        p.loc[last[3], "futret"] = np.inf
        out, diag = random_forest_fusion(p, ["f1", "f2"], **_rf_test_options(), return_diagnostics=True)
        assert out.loc[last[:3], "sig"].isna().all() and out.loc[last[3:], "sig"].notna().all()
        assert np.isinf(out.loc[last[3], "futret"])
        assert diag["training_log"].iloc[-1].n_predictable == 17
        assert diag["training_log"].iloc[-1].n_unpredictable == 3

    def test_reproducibility_and_range(self):
        p = _rf_test_panel()
        cols = ["f1", "f2", "f3"]
        a, da = random_forest_fusion(p, cols, **_rf_test_options(), return_diagnostics=True)
        b, db = random_forest_fusion(p, cols, **_rf_test_options(), return_diagnostics=True)
        pd.testing.assert_frame_equal(a, b)
        for key in da:
            pd.testing.assert_frame_equal(da[key], db[key])
        shuffled = p.sample(frac=1, random_state=123)
        c = random_forest_fusion(shuffled, cols, **_rf_test_options()).sort_values(["date", "Stkcd"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(a, c)
        valid = a.sig.dropna()
        assert len(valid) > 0 and valid.between(0, 1).all()
        np.testing.assert_allclose(valid * 7, np.rint(valid * 7), atol=1e-12)

    def test_public_helpers_reused(self):
        from unittest.mock import patch, Mock
        p = _rf_test_panel(n_dates=5)
        prepare = Mock(wraps=_fusion_prepare)
        check = Mock(wraps=_fusion_check_history)
        history = Mock(wraps=_history)
        forbidden = Mock(side_effect=AssertionError("RF 不得调用 IC 或线性融合"))
        with patch.dict(vars(random_forest), {"_fusion_prepare": prepare, "_fusion_check_history": check,
                                   "_history": history, "_ic_data": forbidden, "_fuse": forbidden}), \
                patch.multiple(common, _ic_data=forbidden, _fuse=forbidden):
            random_forest_fusion(p, ["f1", "f2"], **_rf_test_options())
        assert prepare.call_count == check.call_count == 1 and history.call_count >= 4
        assert forbidden.call_count == 0


if __name__ == "__main__":
    unittest.main()
