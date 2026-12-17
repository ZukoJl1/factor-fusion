# 调用示例

## JSON 与命令行

从 [七方法示例配置](../assets/config_template.json) 复制所需字段到研究目录。示例采用月频，明确指定了 36/24 的传统历史窗口与 73/72 的 RF 窗口。只保留要计算的方法，并根据用户输入替换路径、字段和参数。

```bash
SKILL_DIR="$HOME/.codex/skills/factor-fusion"
python3 -B "$SKILL_DIR/scripts/run_fusion.py" --config ./config.json
```

三个入口形式互斥。单方法配置用 `method` 和 `method_params`，多方法用 `methods` 对象，分层配置用 `layers` 列表。顶层 `columns` 指定共享列映射。输出目录及输入文件的相对路径以 JSON 文件所在目录为准。

### 只算等权，允许部分缺失

```json
{
  "input_file": "value.csv",
  "feature_cols": ["BP", "EP", "SP"],
  "method": "equal",
  "preprocess_mode": "standard",
  "preprocess_params": {"min_coverage": 0},
  "method_params": {"missing_policy": "ignore"},
  "output": {"directory": "output", "format": "feather"}
}
```

已完成预处理的面板可用 `preprocess_mode: "skip"` 并去掉预处理参数。等权及 PCA 缺少收益列时补全空列，合成信号不使用收益。其余方法需要已有的未来收益。

### 批量计算及自定义字段

```json
{
  "input_file": "panel.parquet",
  "columns": {"date_col": "dt", "code_col": "ticker", "ret_col": "forward", "label_end_col": "exit_date"},
  "feature_cols": ["BP", "EP", "ROE"],
  "frequency": "m",
  "methods": {
    "equal": {},
    "icir": {"windows": [24, 36], "window_weights": [0.4, 0.6], "min_periods": 18},
    "max_icir": {"window": 36, "min_periods": 24},
    "pca": {"return_weight": true}
  },
  "output": {"directory": "output", "format": "parquet"}
}
```

### 多层融合

```json
{
  "input_file": "panel.feather",
  "columns": {"label_end_col": "label_end"},
  "frequency": "m",
  "layers": [
    {"name": "value", "method": "equal", "features": ["BP", "EP", "SP"]},
    {"name": "quality", "method": "pca", "features": ["ROE", "ROA", "CFO"]},
    {"name": "momentum", "method": "icir", "features": ["MOM_1M", "MOM_3M", "MOM_12M"],
     "method_params": {"windows": [24], "min_periods": 18}},
    {"name": "final", "method": "max_icir", "features": ["value", "quality", "momentum"],
     "preprocess_mode": "standard", "preprocess_params": {"outlier": null, "zscore": true},
     "method_params": {"window": 36, "min_periods": 24}}
  ]
}
```

每层可以引用原始列和其他层的名字。层名不能与原列、其他层或保留名称冲突。按照依赖顺序执行，每层的 `sig` 按已验证的原始行序写入同名列，保留真实收益及标签结束日。所有层均导出。下游历史方法须等待上游生成足够多的有效信号。层内预处理参数对象整体覆盖顶层同类设置。某层指定 `skip` 时不继承顶层预处理参数，该层也应省略预处理参数。

## Python

从 Skill 根目录运行，或将其绝对路径置于 sys.path 首位。此处的 panel 为已载入的原始股票面板。

```python
from scripts.run_fusion import run_fusion, run_config

result = run_fusion(
    data=panel, feature_cols=["BP", "EP", "ROE"], method="max_icir",
    columns={"label_end_col": "label_end"},
    preprocess_mode="standard", preprocess_params={"min_coverage": 0.8},
    method_params={"window": 36, "min_periods": 24, "covariance": "ledoit_wolf"},
    return_diagnostics=True,
)
signal = result.signal
summary = result.summary
parameters = result.config

batch = run_config("config.json")
print(batch.output_dir, list(batch.results))
```

`run_fusion` 默认只返回内存结果，不计算可选诊断。传 `output_params={"directory": "output"}` 可写文件。单方法 RF 的专用预处理通过 `preprocess_params` 传入，诊断可从 `result.diagnostics["training_log"]` 读取。PCA 诊断键为 `loadings`。方法显式设置的 return_weight 或 return_diagnostics 优先。

`run_config` 也接受 Python 字典。配合 `data=panel` 时省略 input_file，配合 `save=False` 时不写文件。字典相对路径以当前目录为准。若未显式设置 return_diagnostics，批量入口跟随 output.save_diagnostics。保留九个底层接口，例如 `from scripts import pre_treat, max_ICIR_weight`。

## 交付及复跑

输出位于新建的 `fusion_时间_标识/` 中，默认格式为 Feather。各文件对应以下用途。

- `signals/<名称>.<格式>` 为四列信号。多方法及分层另有 `signals/combined.<格式>`，设置 `combined=false` 可关闭。仅单方法文件受 `dropna=true` 影响，合并表和覆盖率始终保留全样本。
- `diagnostics/signal_coverage.csv` 为逐期覆盖率。其余诊断按方法或层名加前缀，例如 `pca_loadings.csv`、`rf_feature_importance.csv`、`rf_training_log.csv`。
- `summary.json` 包含全部方法摘要。默认保存 `config.json` 供复跑。文件输入会记录绝对路径；DataFrame 输入复跑时重新传入同一面板。实际参数记录在 `effective_runs`，该字段只用于审计。修改参数时更新原始配置字段。
- 可直接把已保存的 config.json 再交给 --config。复现时保持输入数据及行列口径、运行环境、脚本版本和实际参数一致。每次保存生成独立目录。
