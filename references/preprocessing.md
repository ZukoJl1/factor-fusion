# 预处理选择

| preprocess_mode | 适用输入 |
|---|---|
| auto | 默认把输入视作原始面板。普通方法用 pre_treat，RF 用 rf_pre_treat |
| standard | 明确指定普通预处理，限前六种方法 |
| rf | 明确指定随机森林专用预处理 |
| skip | 已按对应方法处理过的面板，直接传入融合函数，勿同时提供预处理参数 |

普通方法依次处理无穷值、原始覆盖率、方向、异常值、排名、中性化及标准化。默认 MAD 的 5 倍缩尾，MAD 为零时跳过。默认不排名、不中性化、执行截面 Z 分数。

- `directions` 是本层因子名到 +1 或 -1 的映射。`outlier` 支持 mad、std、quantile 或 null。可配置 `limits`、`multiple` 以及 `outlier_action` 的 winsor 或 trim。
- `rank=true` 时按平均秩变换为 (r−0.5)/N，`rank_scale` 可为 unit、centered 或 signed。若希望仅保留排名，另设 `zscore=false`。
- 普通中性化请在 `preprocess_params` 中显式给出 `neutralize=true` 以及 `neutral_cols` 数值暴露和/或 `industry_col`。数值暴露按原值使用，需要对数市值时传入事先生成的可用列。禁止使用未来收益和兑现日期。
- 默认 `min_coverage=0.8` 按原始因子占比过滤。若允许任意比例缺失，配合使用 `min_coverage=0` 和融合参数 `missing_policy="ignore"`。整行原本全空始终无效。
- 普通融合默认 propagate，任何指定因子缺失即无信号。ignore 仅对可用暴露的权重重归一，完整行也归一化。`missing_normalization="sum"` 采用普通和，负总和可能翻转方向。`"l1"` 采用绝对值之和。历史权重不可估计或分母近零时保留 NaN。

批量和多层中，普通预处理放入 `preprocess_params`，RF 配置放入 `rf_preprocess_params`。单独调用 RF 的 Python 入口用 `preprocess_params`。不要将普通的 ignore 或 Z 分数参数套入 RF。详见 [RF 规则](random_forest.md)。
