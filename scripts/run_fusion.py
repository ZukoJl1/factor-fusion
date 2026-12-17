"""单方法、批量与分层融合。命令行用法见 --help。"""

import argparse
from dataclasses import dataclass
import inspect
import json
from pathlib import Path
import sys

import pandas as pd

if not __package__:  # 支持从任意工作目录直接调用本文件
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "scripts"

from . import (
    pre_treat, rf_pre_treat, equal_weight, ICIR_weight, max_ICIR_weight,
    factor_return_weight, max_IC_weight, PCA_weight, random_forest_fusion,
)
from .data_io import read_panel, save_results, _json_value
from .random_forest import _rf_model_params
from .validation import (
    check_result, effective, mapping, names, options, ordered_layers,
    require, validate_panel, validate_params,
)

METHODS = {
    "equal": equal_weight, "icir": ICIR_weight, "max_icir": max_ICIR_weight,
    "factor_return": factor_return_weight, "max_ic": max_IC_weight,
    "pca": PCA_weight, "rf": random_forest_fusion,
}
BASELINE_SHA256 = "70a0d6b8672e63a9d4be7a74ba0d74247119eb00d11c2719acbbeb6ba7d79293"


@dataclass
class FusionResult:
    signal: pd.DataFrame
    diagnostics: dict
    config: dict
    summary: dict
    output_dir: Path | None = None


@dataclass
class BatchResult:
    results: dict
    config: dict
    output_dir: Path | None = None


def _method_params(method, fields, params, frequency, diagnostics):
    fn = METHODS[method]
    allowed = set(inspect.signature(fn).parameters) - {"data", "feature_cols"}
    given = options(params, allowed, method)
    for key in allowed.intersection(fields):
        fixed = key in ("date_col", "code_col", "ret_col")
        fixed |= key == "label_end_col" and fields[key] is not None
        if fixed and key in given and given[key] != fields[key]:
            raise ValueError(f"{key} 请通过 columns 统一指定。")
        given.setdefault(key, fields[key])
    if method == "icir" and frequency is not None:
        given.setdefault("freq", frequency)
    if method == "rf":
        given.setdefault("return_diagnostics", diagnostics)
    if method == "pca":
        given.setdefault("return_weight", diagnostics)
    resolved = effective(fn, given)
    validate_params(method, resolved)
    return resolved


def _prepare(panel, features, fields, mode, prep, cache):
    if mode == "skip":
        if prep:
            raise ValueError("skip 模式不能同时指定预处理参数。")
        return panel, {}
    fn = rf_pre_treat if mode == "rf" else pre_treat
    allowed = set(inspect.signature(fn).parameters) - {"data", "feature_cols", "date_col", "code_col"}
    kwargs = options(prep, allowed, "preprocess_params")
    kwargs.update(date_col=fields["date_col"], code_col=fields["code_col"])
    if mode == "rf":
        for col in ("industry_col", "total_cap_col"):
            kwargs.setdefault(col, fields[col])
    resolved = effective(fn, kwargs)
    validate_params(mode, resolved)
    extra = []
    if mode == "rf":
        extra = [resolved["industry_col"], resolved["total_cap_col"]]
    else:
        if not 0 <= resolved["min_coverage"] <= 1:
            raise ValueError("min_coverage 必须在 [0, 1] 内。")
        directions = resolved["directions"] or {}
        if set(directions) - set(features) or any(v not in (-1, 1) for v in directions.values()):
            raise ValueError("directions 仅能给当前因子指定 +1 或 -1。")
        if resolved["neutralize"]:
            extra = list(resolved["neutral_cols"] or [])
            if resolved["industry_col"] is not None:
                extra.append(resolved["industry_col"])
    if set(extra) & {fields["ret_col"], fields["label_end_col"], "futret", "label_end"}:
        raise ValueError("不能将未来收益或标签结束日作为预处理控制变量。")
    require(panel, extra)
    if cache is None:
        return fn(panel, features, **resolved), resolved
    # 缓存仅在同一面板的一次 methods 批量调用中有效。
    key = (mode, tuple(features), json.dumps(resolved, sort_keys=True, default=_json_value))
    if key not in cache:
        cache[key] = fn(panel, features, **resolved)
    return cache[key], resolved


def _single(panel, features, method, fields, mode, prep, method_params,
            frequency, diagnostics, cache=None):
    if method not in METHODS:
        raise ValueError(f"未知方法 {method!r}。可用方法 {list(METHODS)}。")
    if not isinstance(diagnostics, bool):
        raise ValueError("return_diagnostics 必须是布尔值。")
    if frequency is not None and frequency not in ("d", "w", "m", "y"):
        raise ValueError("frequency 可选 d、w、m、y。")
    if mode == "auto":
        mode = "rf" if method == "rf" else "standard"
    if mode not in ("standard", "rf", "skip") or (mode != "skip" and (method == "rf") != (mode == "rf")):
        raise ValueError(f"{method} 不适用预处理模式 {mode!r}。")
    features = names(features, "feature_cols")
    params = _method_params(method, fields, method_params, frequency, diagnostics)
    end_col = params.get("label_end_col", fields["label_end_col"])
    panel, dates = validate_panel(panel, features, fields, method, end_col)
    if method == "factor_return":
        controls = [params["industry_col"], params["total_cap_col"]]
        if params["regression"] == "wls":
            controls.append(params["float_cap_col"])
        if set(controls) & {fields["ret_col"], end_col, "futret", "label_end"}:
            raise ValueError("回归控制变量中包含收益或标签结束日。")
        require(panel, controls)
    prepared, preprocessing = _prepare(panel, features, {**fields, "label_end_col": end_col},
                                       mode, prep, cache)
    result = METHODS[method](prepared, features, **params)
    diag = {}
    if isinstance(result, tuple):
        signal, details = result
        diag = {"loadings": details} if method == "pca" else dict(details)
    else:
        signal = result
    if method == "rf":
        params["model_params"], _ = _rf_model_params(
            params["model_params"], len(features), params["random_state"])
        if params["return_diagnostics"] and mode == "rf":
            diag["preprocess_diagnostics"] = pd.DataFrame(
                prepared.attrs.get("rf_preprocess_diagnostics", []),
                columns=["date", "feature", "n_samples", "design_rank", "reason"])
    check_result(signal, panel, dates, fields)
    valid = signal.sig.notna()
    summary = dict(method=method, n_features=len(features), n_rows=len(signal),
                   n_dates=int(signal.date.nunique()), n_stocks=int(signal.Stkcd.nunique()),
                   start=signal.date.min(), end=signal.date.max(), n_valid=int(valid.sum()),
                   coverage=float(valid.mean()),
                   first_valid=signal.loc[valid, "date"].min() if valid.any() else None)
    if "training_log" in diag:
        summary["training_status"] = diag["training_log"].status.value_counts().to_dict()
        summary["preprocess_issues"] = len(diag.get("preprocess_diagnostics", []))
    actual = dict(method=method, feature_cols=features, preprocess_mode=mode,
                  preprocess_params=preprocessing, method_params=params)
    return FusionResult(signal, diag, actual, summary)


def run_fusion(data, feature_cols, method, *, columns=None, preprocess_mode="auto",
               preprocess_params=None, method_params=None, return_diagnostics=False,
               frequency=None, output_params=None):
    """对 DataFrame 或文件运行一次融合。仅在提供 output_params 时写入文件。"""
    config = dict(method=method, feature_cols=feature_cols, columns=columns or {},
                  preprocess_mode=preprocess_mode, preprocess_params=preprocess_params or {},
                  method_params=method_params or {}, return_diagnostics=return_diagnostics,
                  frequency=frequency)
    if isinstance(data, (str, Path)):
        config["input_file"] = str(data)
        data = None
    if output_params is not None:
        config["output"] = output_params
    return run_config(config, data=data, save=output_params is not None).results[method]


def _path(path, base):
    value = Path(path).expanduser()
    return (value if value.is_absolute() else base / value).resolve()


def _output(raw, base):
    cfg = options(raw, {"directory", "output_dir", "format", "dropna", "save_diagnostics",
                        "save_config", "combined"}, "output")
    if "output_dir" in cfg:
        if "directory" in cfg:
            raise ValueError("请只指定一个输出目录。")
        cfg["directory"] = cfg.pop("output_dir")
    cfg["directory"] = str(_path(cfg.get("directory", "output"), base))
    if cfg.setdefault("format", "feather") not in ("csv", "feather", "parquet"):
        raise ValueError("输出格式可选 feather、parquet 或 csv。")
    for key in ("dropna", "save_config", "save_diagnostics", "combined"):
        if not isinstance(cfg.setdefault(key, key != "dropna"), bool):
            raise ValueError(f"output.{key} 必须为布尔值。")
    return cfg


def _unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"JSON 键重复 {key!r}。")
        obj[key] = value
    return obj


def run_config(config, *, data=None, save=True):
    """执行一份配置。文件内路径相对配置文件，字典内路径相对工作目录。"""
    base = Path.cwd()
    if isinstance(config, (str, Path)):
        path = _path(config, base)
        config = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys)
        base = path.parent
    cfg = options(config, {
        "method", "methods", "method_params", "layers", "feature_cols", "frequency",
        "input_file", "columns", "preprocess_mode", "preprocess_params", "rf_preprocess_params",
        "return_diagnostics", "output", "effective_runs", "baseline_sha256",
    }, "config")
    if sum(k in cfg for k in ("method", "methods", "layers")) != 1:
        raise ValueError("请指定 method、methods 或 layers 中的一项。")
    if "method" not in cfg and "method_params" in cfg:
        raise ValueError("批量和分层配置请分别在各方法或各层中填写 method_params。")
    fields = mapping(cfg.get("columns"))
    out = _output(cfg.get("output"), base)
    if data is None:
        if not cfg.get("input_file"):
            raise ValueError("请提供 input_file 或传入 data。")
        cfg["input_file"] = str(_path(cfg["input_file"], base))
        data = read_panel(cfg["input_file"], code_col=fields["code_col"], date_col=fields["date_col"],
                          label_end_col=fields["label_end_col"] or "label_end")
    elif "input_file" in cfg:
        raise ValueError("请只提供 data 或 input_file 之一。")
    if not isinstance(data, pd.DataFrame):
        raise ValueError("data 应为 DataFrame。")
    results = {}
    cache = {} if "methods" in cfg else None

    def execute(panel, method, features, params, overrides):
        mode = overrides.get("preprocess_mode", cfg.get("preprocess_mode", "auto"))
        diag = overrides.get("return_diagnostics", cfg.get("return_diagnostics", out["save_diagnostics"]))
        if mode == "skip" and "layers" in cfg:
            # 层级 skip 覆盖顶层预处理设置，同时拒绝同层互相冲突的参数。
            prep = overrides.get("preprocess_params") or overrides.get("rf_preprocess_params")
        elif method == "rf":
            default = cfg.get("preprocess_params") if "method" in cfg else None
            prep = overrides.get("rf_preprocess_params", overrides.get(
                "preprocess_params", cfg.get("rf_preprocess_params", default)))
        else:
            prep = overrides.get("preprocess_params", cfg.get("preprocess_params"))
        return _single(panel, features, method, fields, mode, prep, params,
                       cfg.get("frequency"), diag, cache)

    if "layers" in cfg:
        panel = data.copy(deep=False)
        reserved = set(panel.columns) | {fields["ret_col"], "label_end", "futret", "sig"}
        layers = list(ordered_layers(cfg["layers"], reserved))
        for layer in layers:
            name = layer["name"]
            result = execute(panel, layer.get("method"), layer["features"],
                             layer.get("method_params"), layer)
            results[name] = result
            # check_result 已逐行验证日期和代码，按位置写入，避免重复索引对齐偏移。
            panel[name] = result.signal.sig.to_numpy()
    else:
        methods = cfg.get("methods") if "methods" in cfg else {cfg["method"]: cfg.get("method_params")}
        if not isinstance(methods, dict) or not methods:
            raise ValueError("methods 必须是非空的方法与参数对象。")
        for method, params in methods.items():
            results[method] = execute(data, method, cfg.get("feature_cols"), params, {})
    cfg.update(output=out, baseline_sha256=BASELINE_SHA256,
               effective_runs={key: result.config for key, result in results.items()})
    directory = save_results(results, cfg, **out) if save else None
    for result in results.values():
        result.output_dir = directory
    return BatchResult(results, cfg, directory)


def main():
    parser = argparse.ArgumentParser(description="股票因子融合，支持单方法、批量与多层配置。")
    parser.add_argument("--config", required=True, type=Path, help="UTF-8 JSON 配置文件")
    parser.add_argument("--no-save", action="store_true", help="执行并打印摘要，不写入结果")
    args = parser.parse_args()
    try:
        batch = run_config(args.config, save=not args.no_save)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({"output_dir": batch.output_dir,
                      "summary": {k: r.summary for k, r in batch.results.items()}},
                     ensure_ascii=False, default=_json_value, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
