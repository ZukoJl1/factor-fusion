"""用固定种子生成虚构月度面板，在内存中运行七种融合算法。"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_fusion import run_config


def synthetic_panel(features):
    months, stocks = 76, 44
    rng = np.random.default_rng(1225)
    dates = pd.date_range("2015-01-01", periods=months + 1, freq="MS").strftime("%Y%m%d")
    size = months * stocks
    x = rng.normal(size=(size, len(features)))
    panel = pd.DataFrame(x, columns=features)
    panel["date"] = np.repeat(dates[:-1].to_numpy(), stocks)
    panel["label_end"] = np.repeat(dates[1:].to_numpy(), stocks)
    panel["Stkcd"] = np.tile([f"{i:06d}" for i in range(stocks)], months)
    panel["industry"] = np.tile(["ABC"[i % 3] for i in range(stocks)], months)
    panel["total_cap"] = np.exp(rng.normal(10, .8, size))
    panel["float_cap"] = panel.total_cap * rng.uniform(.2, .95, size)
    panel["futret"] = .05 * x[:, 0] - .01 * x[:, 1] + rng.normal(0, .035, size)
    panel.loc[panel.date == dates[-2], "futret"] = np.nan
    return panel


def main():
    config = json.loads((ROOT / "assets/config_template.json").read_text(encoding="utf-8"))
    config.pop("input_file")
    panel = synthetic_panel(config["feature_cols"])
    results = run_config(config, data=panel, save=False).results
    if len(results) != 7:
        raise RuntimeError("示例配置应包含七种融合方法。")
    print("方法           首个有效日    有效行 / 总行数")
    for name, result in results.items():
        summary = result.summary
        if not summary["n_valid"] or len(result.signal) != len(panel):
            raise RuntimeError(f"{name} 未生成有效信号或行数不一致。")
        print(f"{name:14} {summary['first_valid']}  {summary['n_valid']:5} / {len(panel)}")


if __name__ == "__main__":
    main()
