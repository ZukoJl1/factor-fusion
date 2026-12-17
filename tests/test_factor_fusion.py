"""传统融合方法的合成面板、手算样例与时序回归测试。"""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import (
    ICIR_weight, PCA_weight, equal_weight, factor_return_weight, max_IC_weight,
    max_ICIR_weight, pre_treat,
)
from scripts.common import _fuse, _fusion_return_data, _history, _ic_data


class TraditionalFusionTests(unittest.TestCase):
    def test_equal_weight_and_missing(self):
        p = pd.DataFrame({
            "date": [20200101] * 4, "Stkcd": ["01", "02", "03", "04"],
            "f1": [1., np.nan, 5., np.nan], "f2": [3., 2., np.inf, np.nan],
            "futret": [np.nan] * 4,
        })
        cols = ["f1", "f2"]
        np.testing.assert_array_equal(equal_weight(p, cols).sig, [2., np.nan, np.nan, np.nan])
        np.testing.assert_array_equal(
            equal_weight(p, cols, missing_policy="ignore").sig, [2., 2., 5., np.nan])

    def test_icir_known_rank_correlations(self):
        # 第五期只允许前三期的标签。第四期收益到第五期才兑现。
        p = pd.DataFrame({
            "date": np.repeat(pd.date_range("2020-01-01", periods=5), 4),
            "Stkcd": np.tile(["01", "02", "03", "04"], 5),
            "f1": [1., 2., 3., 4.] * 5,
            "f2": [1., 2., 4., 3.] * 5,
            "futret": [1., 2., 3., 4., 1., 2., 4., 3., 4., 3., 2., 1., 4., 3., 1., 2.] + [np.nan] * 4,
        })
        cols = ["f1", "f2"]
        opts = dict(min_stocks=4, min_periods=3)
        rank_ic = np.array([[1., .8], [.8, 1.], [-1., -.8]])
        mu = rank_ic.mean(axis=0)
        x = p[cols].to_numpy()[-4:]
        got = ICIR_weight(p, cols, windows=(4,), annualize=False, **opts)
        self.assertTrue(got.sig.iloc[:-4].isna().all())
        np.testing.assert_allclose(got.sig.iloc[-4:], x @ (mu / rank_ic.std(axis=0)))
        ridge = 1e-3
        w = np.linalg.solve(np.cov(rank_ic.T, ddof=0) + ridge * np.eye(2), mu)
        got = max_ICIR_weight(p, cols, window=4, ridge=ridge, covariance="sample", **opts)
        self.assertTrue(got.sig.iloc[:-4].isna().all())
        np.testing.assert_allclose(got.sig.iloc[-4:], x @ (w / np.abs(w).sum()), atol=1e-12)

    def test_regression_and_pca(self):
        """验证接口、缺失语义、成熟边界和算法数值。"""
        import inspect

        rng = np.random.default_rng(20260929)
        dates = pd.date_range("2020-01-01", periods=17, freq="MS").strftime("%Y%m%d")
        n = 36
        frames = []
        for i, date in enumerate(dates[:-1]):
            f1 = rng.normal(size=n)
            f2 = 0.25 * f1 + rng.normal(size=n)
            cap = np.exp(rng.normal(10, 0.7, n))
            industry = np.where(np.arange(n) % 2, "A", "B")
            frames.append(pd.DataFrame({"date": date, "Stkcd": [f"{j:06d}.SZ" for j in range(n)],
                "f1": f1, "f2": f2, "industry": industry, "total_cap": cap,
                "float_cap": cap * rng.uniform(0.2, 0.9, n), "label_end": dates[i + 1],
                "futret": 0.04 * f1 + 0.02 * f2 + 0.002 * np.log(cap)
                          + 0.005 * (industry == "A") + rng.normal(0, 0.01, n)}))
        panel = pd.concat(frames, ignore_index=True).sample(frac=1, random_state=7).reset_index(drop=True)
        original = panel.copy(deep=True)
        cols = ["f1", "f2"]
        controls = dict(industry_col="industry", total_cap_col="total_cap", float_cap_col="float_cap")
        history = dict(window=6, min_periods=3, min_stocks=5)
        cases = [(factor_return_weight, dict(**controls, **history)),
                 (max_IC_weight, history), (PCA_weight, {})]
        treated = pre_treat(panel, cols, min_coverage=0)

        # max_IC 可原样接收max_ICIR 的全部公共参数，包括位置参数及默认值。
        old = list(inspect.signature(max_ICIR_weight).parameters.values())
        new = list(inspect.signature(max_IC_weight).parameters.values())
        assert new[:len(old)] == old
        for fun, options in cases:
            out = fun(data=treated, feature_cols=cols, **options)
            assert out.columns.tolist() == ["date", "Stkcd", "sig", "futret"]
            pd.testing.assert_frame_equal(out[["date", "Stkcd", "futret"]], treated[["date", "Stkcd", "futret"]])
            assert out.loc[out.date == dates[-2], "sig"].notna().all()
            assert len(out) == len(panel)
            if fun is not PCA_weight:
                assert out.loc[out.date <= dates[3], "sig"].isna().all()
                assert out.loc[out.date == dates[4], "sig"].notna().all()
                assert fun(treated, cols, **controls if fun is factor_return_weight else {}).sig.isna().all()
            custom = treated.rename(columns={"date": "TRADE_DT", "Stkcd": "S_INFO_WINDCODE", "futret": "forward_ret"})
            got = fun(custom, feature_cols=cols, ret_col="forward_ret", date_col="TRADE_DT",
                      code_col="S_INFO_WINDCODE", **options)
            pd.testing.assert_frame_equal(got, out.rename(columns={"futret": "forward_ret"}))
            empty = fun(treated.iloc[:0], cols, **options)
            assert empty.empty and empty.columns.tolist() == out.columns.tolist()
        pd.testing.assert_frame_equal(panel, original)
        pd.testing.assert_frame_equal(treated, pre_treat(original, cols, min_coverage=0))

        # 当期收益缺失仍出信号；未来扰动不影响过去信号（附带的收益列当然会改变）。
        t = dates[10]
        changed = treated.copy()
        changed.loc[changed.label_end >= t, "futret"] = rng.normal(0, 100, (changed.label_end >= t).sum())
        prefix = treated.loc[treated.date <= t]
        for fun, options in cases[:2]:
            for timing in ({"label_end_col": "label_end"}, {}):
                base = fun(treated, cols, **options, **timing)
                altered = fun(changed, cols, **options, **timing)
                pd.testing.assert_frame_equal(base.loc[base.date <= t, ["date", "Stkcd", "sig"]],
                                              altered.loc[altered.date <= t, ["date", "Stkcd", "sig"]])
                pd.testing.assert_frame_equal(base.loc[base.date <= t].reset_index(drop=True),
                                              fun(prefix, cols, **options, **timing))
            missing_ret = treated.copy()
            missing_ret.loc[missing_ret.date == dates[-2], "futret"] = np.nan
            got = fun(missing_ret, cols, **options)
            np.testing.assert_allclose(got.loc[got.date == dates[-2], "sig"], base.loc[base.date == dates[-2], "sig"])
            assert got.loc[got.date == dates[-2], "futret"].isna().all()
        no_labels = treated.assign(futret=np.nan).drop(columns="label_end")
        pd.testing.assert_series_equal(PCA_weight(treated, cols).sig, PCA_weight(no_labels, cols).sig)

        # 严格成熟：t 当天结束的标签、任何股票缺结束日的形成期都不能进入窗口。
        ic, end = _ic_data(treated, cols, "futret", "date", "label_end", 1, "spearman", 5)
        h = _history(ic, end, dates[6], 6)
        assert len(h) == 5 and h.index[-1] == dates[4]
        bad_end = treated.copy()
        bad_end.loc[bad_end.index[bad_end.date == dates[0]][0], "label_end"] = None
        for stats, ends in (_ic_data(bad_end, cols, "futret", "date", "label_end", 1, "spearman", 5),
                            _fusion_return_data(bad_end, cols, "date", "futret", "label_end", 1, 5,
                                                "wls", "industry", "total_cap", "float_cap")):
            assert dates[0] not in _history(stats, ends, dates[6], None).index

        # 已知回归斜率验证符号保留、近零净和、半衰期、无隐式预处理和逐股缺失归一化。
        fit = panel.copy()
        for _, part in fit.groupby("date"):
            a = np.column_stack([np.ones(len(part)), np.log(part.total_cap), (part.industry == "A").astype(float)])
            x = part[cols].to_numpy()
            q, _ = np.linalg.qr(x - a @ np.linalg.lstsq(a, x, rcond=None)[0])
            fit.loc[part.index, cols] = q
        for scores in (np.array([-0.1, -0.2]), np.array([0.1, -0.1 + 1e-13])):
            fit["futret"] = fit[cols].to_numpy() @ scores
            w = scores / np.abs(scores).sum()
            opts = dict(**controls, **history, regression="ols", score_normalization="signed_l1")
            for history_weight in ("mean", "half_life"):
                got = factor_return_weight(fit, cols, **opts, history_weight=history_weight, half_life=4)
                mature = got.date >= dates[4]
                np.testing.assert_allclose(got.loc[mature, "sig"], fit.loc[mature, cols].to_numpy() @ w, atol=1e-12)
            partial = fit.copy()
            ids = partial.index[partial.date == dates[-2]][:3]
            partial.loc[ids[0], "f1"] = np.nan
            partial.loc[ids[1], cols] = np.nan
            for normalization in ("sum", "l1"):
                got = factor_return_weight(partial, cols, **opts, missing_policy="ignore",
                                           missing_normalization=normalization)
                assert np.isnan(got.loc[ids[1], "sig"])
                expected = partial.loc[ids[0], "f2"] * w[1] / (w[1] if normalization == "sum" else abs(w[1]))
                np.testing.assert_allclose(got.loc[ids[0], "sig"], expected, atol=1e-12)
                expected_out = _fuse(partial, cols, pd.Series(w, index=cols), "date", "Stkcd", "futret",
                                     "ignore", normalization)
                np.testing.assert_allclose(got.loc[ids, "sig"], expected_out.loc[ids, "sig"], atol=1e-12, equal_nan=True)
            assert np.isnan(factor_return_weight(partial, cols, **opts).loc[ids[0], "sig"])

        # 保留全非正 IC 等权回退，但仅在历史充分后触发。
        negative = fit.assign(futret=-(fit.f1 + fit.f2))
        got = max_IC_weight(negative, cols, **history, ic_kind="pearson")
        mature = got.date >= dates[4]
        np.testing.assert_allclose(got.loc[mature, "sig"], negative.loc[mature, cols].mean(axis=1))
        assert got.loc[~mature, "sig"].isna().all()

        # max IC 正常估计、ignore 与 propagate；历史不足不能被 ignore 跳过。
        partial = treated.copy()
        ids = partial.index[partial.date == dates[-2]][:2]
        partial.loc[ids[0], "f1"] = np.nan
        partial.loc[ids[1], cols] = np.nan
        assert np.isnan(max_IC_weight(partial, cols, **history).loc[ids[0], "sig"])
        got = max_IC_weight(partial, cols, **history, missing_policy="ignore", nominal_weight_cap=0.5)
        np.testing.assert_allclose(got.loc[ids[0], "sig"], partial.loc[ids[0], "f2"])
        assert np.isnan(got.loc[ids[1], "sig"])
        assert got.loc[got.date <= dates[3], "sig"].isna().all()

        # 五因子不同缺失位置：必须在共同完整样本的同一尺度计算 PC1。
        five = panel.loc[panel.date == dates[0]].reset_index(drop=True).copy()
        fcols = [f"f{i}" for i in range(1, 6)]
        x = rng.normal(size=(len(five), 5)) * [1, 3, 6, 10, 20] + [3, 2, 1, -4, 8]
        x[:5] += 30
        five[fcols] = x
        for i, col in enumerate(fcols):
            five.loc[i, col] = np.nan
        complete = five[fcols].dropna()
        centered = (five[fcols] - complete.mean()) / complete.std(ddof=0)
        v = np.corrcoef(complete.to_numpy(), rowvar=False)
        ev, vectors = np.linalg.eigh(v)
        u = vectors[:, -1]
        if (u.sum() if abs(u.sum()) > 1e-12 else u[np.argmax(abs(u))]) < 0:
            u = -u
        out, loading = PCA_weight(five, fcols, return_weight=True)
        np.testing.assert_allclose(loading.loc[0, fcols].to_numpy(dtype=float), u, atol=1e-12)
        np.testing.assert_allclose(v @ u, ev[-1] * u)
        np.testing.assert_allclose(np.linalg.norm(u), 1)
        np.testing.assert_allclose(loading.loc[0, "EVR1"], ev[-1] / ev.sum())
        np.testing.assert_allclose(out.sig, centered.to_numpy() @ u, atol=1e-12, equal_nan=True)
        assert out.loc[:4, "sig"].isna().all()
        available = centered.notna().to_numpy()
        for normalization in ("sum", "l1"):
            numerator = np.where(available, centered.to_numpy() * u, 0).sum(axis=1)
            denominator = np.where(available, u if normalization == "sum" else abs(u), 0).sum(axis=1)
            expected = np.divide(numerator, denominator, out=np.full(len(five), np.nan),
                                 where=abs(denominator) > 1e-12)
            got = PCA_weight(five, fcols, missing_policy="ignore", missing_normalization=normalization)
            np.testing.assert_allclose(got.sig, expected, atol=1e-12, equal_nan=True)
        one = PCA_weight(five, ["f1"])
        np.testing.assert_allclose(one.sig, (five.f1 - five.f1.mean()) / five.f1.std(ddof=0), equal_nan=True)
        assert PCA_weight(five.assign(f1=1, f2=np.nan), cols).sig.isna().all()
        assert PCA_weight(five.iloc[:2], fcols).sig.isna().all()
        with_constant = five.assign(constant=1.0, absent=np.nan)
        assert PCA_weight(with_constant, ["f1", "constant", "absent"]).sig.isna().all()
        got = PCA_weight(with_constant, ["f1", "constant", "absent"], missing_policy="ignore")
        np.testing.assert_allclose(got.sig, one.sig, equal_nan=True)

        # 非法边界及已停用接口参数不能被静默忽略。
        def raises_value_error(call):
            try:
                call()
            except ValueError:
                return
            raise AssertionError("预期 ValueError")
        for fun, options in cases[:2]:
            for name, value in (("min_periods", 0), ("window", 0), ("min_stocks", 0),
                                ("label_lag", 0), ("rebalance_every", 0)):
                raises_value_error(lambda: fun(treated, cols, **dict(options, **{name: value})))
            expanding = fun(treated, cols, **dict(options, window=None, rebalance_every=2))
            assert expanding.loc[expanding.date == dates[-2], "sig"].notna().all()
        raises_value_error(lambda: factor_return_weight(treated, cols, **controls, score_normalization="signed_sum"))
        for fun, options in cases:
            raises_value_error(lambda: fun(treated.drop(columns="futret"), cols, **options))
            raises_value_error(lambda: fun(treated, cols, **options, missing_policy="invalid"))


if __name__ == "__main__":
    unittest.main()
