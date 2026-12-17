# 前六种方法

所有方法均保留优化版默认设置。下表说明实际估计对象，具体函数可直接查阅 [线性融合](../scripts/linear_fusion.py) 和 [PCA](../scripts/pca_fusion.py)。

| 调用名 | 函数 | 计算与专用参数 |
|---|---|---|
| equal | equal_weight | 因子等权。ignore 时对可用因子求均值 |
| icir | ICIR_weight | 历史 IC 均值与波动之比。`windows` 默认 [52]，多窗口按 window_weights 混合，所有窗口应满足门槛。默认年化，日、周、月、年分别按 252、50、12、1 的平方根缩放。支持 decay、half_life、negative、normalize、shrink_to_equal |
| max_icir | max_ICIR_weight | 用相同完整历史 IC 样本的协方差矩阵和均值解线性方程，按权重绝对值和归一化。默认 ledoit_wolf，支持 sample 和 ridge |
| factor_return | factor_return_weight | 每期每个因子单独回归，控制行业与总市值对数。默认 wls，目标权重为流通市值平方根，ols 可省去流通市值。history_weight 选 mean 或 half_life，score_normalization 选 positive_simplex 或 signed_l1 |
| max_ic | max_IC_weight | 历史 IC 均值配合当期股票因子截面相关矩阵。SLSQP 求解非负且和为 1 的权重，单项上限为 nominal_weight_cap 与 1/K 的较大者。历史 IC 的 ic_kind 与截面 corr_method 独立 |
| pca | PCA_weight | 用当期共同完整样本估计相关矩阵并标准化打分。return_weight 开启时给出载荷、EVR1 和近重根标记。部分缺失股票的可用载荷重归一得分与完整投影含义不同 |

历史方法默认 `min_periods=20`、`min_stocks=5`、`label_lag=1`、`rebalance_every=1`。除 ICIR 使用 windows，其他三个历史方法使用 `window=52`。扩展窗口为 null，ICIR 用 [null]。这些数字全部按面板形成期计。frequency 仅向 ICIR 传递年化频率，方法内 freq 优先。不会根据频率自动换算窗口或重采样。

历史不足保持 NaN。原算法已有的确定性回退继续执行，例如历史充分但最大 IC 的均值全部非正时取等权。优化失败不另选算法。只有 PCA 和 RF 提供模型附表，五种加权法不会虚构额外权重表。
