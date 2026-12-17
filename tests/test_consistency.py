"""对照优化版逐值验证 Python 入口。可用 FACTOR_FUSION_BASELINE 指定原始文件。"""
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts
from scripts.run_fusion import run_config, run_fusion

BASELINE = Path(os.environ.get("FACTOR_FUSION_BASELINE", ROOT.parent / "factor_fusion改1_优化版.ipynb"))
SHA256 = "70a0d6b8672e63a9d4be7a74ba0d74247119eb00d11c2719acbbeb6ba7d79293"
METHODS = {
    "equal": "equal_weight",
    "icir": "ICIR_weight",
    "max_icir": "max_ICIR_weight",
    "factor_return": "factor_return_weight",
    "max_ic": "max_IC_weight",
    "pca": "PCA_weight",
    "rf": "random_forest_fusion",
}


def baseline_functions():
    if not BASELINE.is_file() and "FACTOR_FUSION_BASELINE" not in os.environ:
        raise unittest.SkipTest("未找到优化版，可设置 FACTOR_FUSION_BASELINE 后重试")
    contents = BASELINE.read_bytes()
    if hashlib.sha256(contents).hexdigest() != SHA256:
        raise ValueError("优化版哈希不符，已停止加载参考代码。")
    # 只执行经过完整校验的固定版本，不运行任何外部传入的其他 notebook。
    namespace = {"__name__": "factor_fusion_reference"}
    for cell in json.loads(contents)["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            exec(compile(source, f"<reference:{cell['id']}>", "exec"), namespace)
    return namespace


def panel(n_dates, n_stocks, seed, n_factors=3):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=n_dates + 1, freq="MS").strftime("%Y%m%d")
    n_rows = n_dates * n_stocks
    cols = [f"f{i}" for i in range(n_factors)]
    x = rng.normal(size=(n_rows, n_factors))
    p = pd.DataFrame(x, columns=cols)
    p["date"] = np.repeat(dates[:-1].to_numpy(), n_stocks)
    p["label_end"] = np.repeat(dates[1:].to_numpy(), n_stocks)
    p["Stkcd"] = np.tile([f"{j:06d}" for j in range(n_stocks)], n_dates)
    p["industry"] = np.tile(["ABC"[j % 3] for j in range(n_stocks)], n_dates)
    p["total_cap"] = np.exp(rng.normal(10., .8, n_rows))
    p["float_cap"] = p.total_cap * rng.uniform(.2, .95, n_rows)
    p["futret"] = .5 * x[:, 0] - .1 * x[:, 1] + rng.normal(0, .35, n_rows)
    p.loc[p.date.eq(dates[-2]), "futret"] = np.nan
    return p.sample(frac=1., random_state=123), cols


class EntryPointTests(unittest.TestCase):
    """无需原 notebook 也可以验证入口对收益、重复键和未来标签的处理。"""

    def test_end_column_cannot_be_disabled_by_method(self):
        p, cols = panel(8, 32, seed=258)
        p["label_end"] = "20250101"
        params = dict(windows=[6], min_periods=2)
        cfg = dict(columns={"label_end_col": "label_end"}, feature_cols=cols,
                   methods={"icir": params})
        self.assertTrue(run_config(cfg, data=p, save=False).results["icir"].signal.sig.isna().all())
        for value in (None, "other_date"):
            params["label_end_col"] = value
            with self.assertRaisesRegex(ValueError, "label_end_col"):
                run_config(cfg, data=p, save=False)

    def test_invalid_decay(self):
        p, cols = panel(8, 32, seed=259)
        for half_life in (0, -1, np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "half_life"):
                run_fusion(p, cols, "icir", method_params=dict(
                    windows=[6], min_periods=2, decay="exponential", half_life=half_life))

    def test_layer_skip_overrides_global_options(self):
        p, cols = panel(4, 30, seed=260, n_factors=4)
        cfg = dict(preprocess_params={"rank": True, "zscore": False}, layers=[
            dict(name="a", features=cols[:2], method="equal"),
            dict(name="b", features=cols[2:], method="pca"),
            dict(name="final", features=["a", "b"], method="equal", preprocess_mode="skip"),
        ])
        results = run_config(cfg, data=p, save=False).results
        expected = (results["a"].signal.sig + results["b"].signal.sig) / 2
        pd.testing.assert_series_equal(expected, results["final"].signal.sig, check_exact=True)
        cfg["layers"][-1]["preprocess_params"] = {"zscore": True}
        with self.assertRaisesRegex(ValueError, "skip"):
            run_config(cfg, data=p, save=False)

    def test_saved_config_roundtrip(self):
        p, cols = panel(6, 32, seed=261)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            p.to_csv(directory / "panel.csv", index=False)
            cfg = dict(input_file="panel.csv", feature_cols=cols, columns={"label_end_col": "label_end"},
                       methods={"equal": {}, "pca": {}, "rf": {
                           "window": 4, "min_periods": 2, "min_stocks": 5,
                           "min_train_samples": 8, "model_params": {"n_estimators": 5}}})
            file = directory / "run.json"
            file.write_text(json.dumps(cfg), encoding="utf-8")
            first = run_config(file)
            second = run_config(first.output_dir / "config.json")
            self.assertNotEqual(first.output_dir, second.output_dir)
            # 1 月和 2 月的标签分别于 2 月和 3 月兑现，4 月首次可用，两期后仍沿用。
            self.assertEqual(first.results["rf"].summary["first_valid"], "20150401")
            self.assertEqual(first.results["rf"].summary["n_valid"], 3 * 32)
            for name in ("equal", "pca", "rf", "combined"):
                key = f"signals/{name}.feather"
                left = pd.read_feather(first.output_dir / key)
                right = pd.read_feather(second.output_dir / key)
                self.assertTrue(left.Stkcd.str.len().eq(6).all())
                pd.testing.assert_frame_equal(left, right, check_exact=True)
            for csv in (first.output_dir / "diagnostics").glob("*.csv"):
                self.assertEqual(csv.read_bytes(), (second.output_dir / "diagnostics" / csv.name).read_bytes())

    def test_optional_return_column(self):
        p, cols = panel(3, 20, seed=29)
        raw = p.drop(columns="futret")
        for method in ("equal", "pca"):
            with self.subTest(method=method):
                expected = getattr(scripts, METHODS[method])(raw.assign(futret=np.nan), cols)
                actual = run_fusion(raw, cols, method=method, preprocess_mode="skip")
                pd.testing.assert_frame_equal(actual.signal, expected, check_exact=True)
        self.assertNotIn("futret", raw)

    def test_invalid_inputs(self):
        p, cols = panel(3, 20, seed=30)
        for frame, features, method in [
            (pd.concat([p, p.iloc[[0]]]), cols, "equal"),
            (p, cols + ["futret"], "max_ic"),
            (p, cols + ["label_end"], "rf"),
            (p.drop(columns="futret"), cols, "icir"),
            (p, cols + ["f0"], "pca"),
        ]:
            with self.subTest(method=method), self.assertRaises(ValueError):
                run_fusion(frame, features, method=method, preprocess_mode="skip")

    def test_no_lookahead(self):
        p, cols = panel(8, 20, seed=31)
        cutoff = sorted(p.date.unique())[6]
        perturbed = p.copy()
        mask = p.label_end.ge(cutoff)
        perturbed.loc[mask, "futret"] = np.arange(mask.sum(), dtype=float)
        perturbed.loc[p.date.gt(cutoff), cols] *= -100.
        for method in ("max_icir", "rf"):
            opts = dict(window=4, min_periods=2, min_stocks=3)
            if method == "rf":
                opts.update(min_train_samples=10, rebalance_every=1,
                            model_params=dict(n_estimators=5, min_samples_leaf=1, min_samples_split=2))
            kwargs = dict(method=method, columns={"label_end_col": "label_end"},
                          method_params=opts, preprocess_mode="auto")
            with self.subTest(method=method):
                a = run_fusion(p, cols, **kwargs).signal
                b = run_fusion(perturbed, cols, **kwargs).signal
                self.assertTrue(a.loc[a.date.eq(cutoff), "sig"].notna().any())
                pd.testing.assert_frame_equal(a.loc[a.date.le(cutoff), ["date", "Stkcd", "sig"]],
                                              b.loc[b.date.le(cutoff), ["date", "Stkcd", "sig"]],
                                              check_exact=True)

    def test_layers_keep_alignment_and_reject_cycles(self):
        p, cols = panel(6, 24, seed=32, n_factors=4)
        p.index = np.arange(len(p)) // 2
        before = p.copy(deep=True)
        cfg = {"layers": [
            {"name": "final", "method": "max_icir", "features": ["value", "quality"],
             "method_params": {"window": 4, "min_periods": 2}},
            {"name": "value", "method": "equal", "features": cols[:2]},
            {"name": "quality", "method": "pca", "features": cols[2:]},
        ], "columns": {"label_end_col": "label_end"}}
        results = run_config(cfg, data=p, save=False).results
        value = scripts.equal_weight(scripts.pre_treat(p, cols[:2]), cols[:2])
        quality = scripts.PCA_weight(scripts.pre_treat(p, cols[2:]), cols[2:])
        groups = p.assign(value=value.sig.to_numpy(), quality=quality.sig.to_numpy())
        features = ["value", "quality"]
        final = scripts.max_ICIR_weight(scripts.pre_treat(groups, features), features,
                                       label_end_col="label_end", window=4, min_periods=2)
        self.assertTrue(final.sig.notna().any())
        for name, expected in (("value", value), ("quality", quality), ("final", final)):
            pd.testing.assert_frame_equal(results[name].signal, expected, check_exact=True)
        pd.testing.assert_frame_equal(p, before, check_exact=True)
        cfg["layers"][1]["features"] = ["final"]
        with self.assertRaises(ValueError):
            run_config(cfg, data=p, save=False)


class NotebookConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = baseline_functions()

    def assert_exact(self, actual, expected):
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
        self.assertEqual(actual.attrs, expected.attrs)

    def test_public_signatures(self):
        for name in (*METHODS.values(), "pre_treat", "rf_pre_treat"):
            with self.subTest(name=name):
                self.assertEqual(inspect.signature(getattr(scripts, name)), inspect.signature(self.ref[name]))

    def test_defaults(self):
        # 75 个形成期允许默认 73/72 窗口真正训练并沿用 500 树模型。
        p, cols = panel(75, 40, seed=125)
        p = p.drop(columns="label_end")
        before = p.copy(deep=True)
        standard = self.ref["pre_treat"](p, cols)
        forest = self.ref["rf_pre_treat"](p, cols)
        self.assert_exact(scripts.pre_treat(p, cols), standard)
        self.assert_exact(scripts.rf_pre_treat(p, cols), forest)
        for method, function in METHODS.items():
            with self.subTest(method=method):
                controls = (dict(industry_col="industry", total_cap_col="total_cap",
                                 float_cap_col="float_cap") if method == "factor_return" else {})
                expected = self.ref[function](forest if method == "rf" else standard, cols, **controls)
                actual = run_fusion(data=p, feature_cols=cols, method=method, columns=controls,
                                    preprocess_mode="auto", return_diagnostics=False)
                self.assertTrue(expected.sig.notna().any(), "比较样本未产生有效信号")
                self.assert_exact(actual.signal, expected)
                self.assert_exact(p, before)

    def test_custom_parameters_and_diagnostics(self):
        p, cols = panel(13, 45, seed=127, n_factors=4)
        p.loc[p.index[::31], "f1"] = np.nan
        p.loc[p.index[::53], "f0"] = np.inf
        p.loc[p.index[::43], "futret"] = np.nan
        p.loc[p.index[0], "label_end"] = None
        p = p.rename(columns={"date": "dt", "Stkcd": "ticker", "futret": "forward",
                              "industry": "sector", "label_end": "exit_date",
                              "total_cap": "cap", "float_cap": "float_mv"})
        before = p.copy(deep=True)
        keys = dict(date_col="dt", code_col="ticker")
        response = dict(ret_col="forward")
        controls = dict(industry_col="sector", total_cap_col="cap", float_cap_col="float_mv")
        end = dict(label_end_col="exit_date")
        history = dict(window=6, min_periods=3, rebalance_every=2)
        partial = dict(missing_policy="ignore", missing_normalization="l1")
        specs = {
            "equal": partial,
            "icir": dict(windows=(6, 8), window_weights=(.2, .8), min_periods=3,
                         decay="exponential", half_life=4, freq="m", normalize=True, **partial),
            "max_icir": dict(**history, covariance="sample", ic_kind="pearson", **partial),
            "factor_return": dict(**history, history_weight="half_life", half_life=4,
                                  score_normalization="signed_l1", **partial),
            "max_ic": dict(**history, corr_method="spearman", nominal_weight_cap=.5, **partial),
            "pca": dict(pca_tie_tolerance=1e-5, **partial),
            "rf": dict(**history, min_stocks=4, min_train_samples=12, random_state=22,
                       model_params=dict(n_estimators=11, max_features=2,
                                         min_samples_split=4, min_samples_leaf=2, max_depth=5)),
        }
        prep = dict(rank=True, min_coverage=.5, directions={"f1": -1}, zscore=False)
        rf_prep = dict(neutralize_exempt_cols=["f0"])
        rf_keys = dict(**keys, industry_col="sector", total_cap_col="cap")
        standard = self.ref["pre_treat"](p, cols, **keys, **prep)
        forest = self.ref["rf_pre_treat"](p, cols, **rf_keys, **rf_prep)
        self.assert_exact(scripts.pre_treat(p, cols, **keys, **prep), standard)
        self.assert_exact(scripts.rf_pre_treat(p, cols, **rf_keys, **rf_prep), forest)
        batch = run_config({
            "methods": specs, "feature_cols": cols, "columns": dict(**keys, **response, **controls, **end),
            "preprocess_params": prep, "rf_preprocess_params": rf_prep, "return_diagnostics": True,
        }, data=p, save=False)
        for method, params in specs.items():
            with self.subTest(method=method):
                history_end = {} if method in {"equal", "pca"} else end
                direct = dict(**keys, **response, **history_end, **params)
                columns = dict(**keys, **response, **history_end)
                if method == "factor_return":
                    direct.update(controls)
                    columns.update(controls)
                if method == "pca":
                    direct["return_weight"] = True
                if method == "rf":
                    direct["return_diagnostics"] = True
                    columns.update(rf_keys)
                prepared = forest if method == "rf" else standard
                ref = self.ref[METHODS[method]](prepared, cols, **direct)
                expected = ref[0] if isinstance(ref, tuple) else ref
                self.assertTrue(expected.sig.notna().any())
                actual = run_fusion(
                    data=p, feature_cols=cols, method=method, columns=columns,
                    preprocess_mode="rf" if method == "rf" else "standard",
                    preprocess_params=rf_prep if method == "rf" else prep,
                    method_params=params, return_diagnostics=True,
                )
                self.assert_exact(actual.signal, expected)
                self.assert_exact(batch.results[method].signal, expected)
                if method == "pca":
                    self.assert_exact(actual.diagnostics["loadings"], ref[1])
                    self.assert_exact(batch.results[method].diagnostics["loadings"], ref[1])
                if method == "rf":
                    for key in ("training_log", "feature_importance"):
                        self.assert_exact(actual.diagnostics[key], ref[1][key])
                        self.assert_exact(batch.results[method].diagnostics[key], ref[1][key])
                skipped = run_fusion(
                    data=prepared, feature_cols=cols, method=method, columns=columns,
                    preprocess_mode="skip", method_params=params, return_diagnostics=False,
                )
                self.assert_exact(skipped.signal, expected)
                self.assert_exact(p, before)


if __name__ == "__main__":
    unittest.main()
