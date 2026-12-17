# 随机森林分类硬投票

使用 [固定实现](../scripts/random_forest.py)，保持因子顺序与随机种子，默认 random_state 为 42。

1. 原始因子按期 5 倍 MAD 缩尾，MAD 为零也压到中位数。同期同行业均值填补，控制行业与总市值对数取 OLS 残差，再按平均秩除以有效样本数。原始全空行最终恢复 NaN。行业、市值无效或回归不可估计保留缺失。显式指定 neutralize_exempt_cols 仅豁免中性化。
2. 先在有限收益股票池内定义标签，按平均秩取前后两端，默认 tail_fraction 为 0.30。与完整特征相交后，各期须满足 min_stocks（默认 20）并同时含有两类。预测取当期所有完整暴露，不依赖当期收益是否已知。
3. 默认 window 73、min_periods 72、label_lag 1 是完整月频一期收益的参考设置，最快第 74 个形成日首次训练。默认总训练样本门槛 min_train_samples 为 100。首次合格即训练，此后每 12 个面板日期重训，到期失败时清空旧模型，逐期重试。
4. model_params 默认 n_estimators 500、max_features 8、min_samples_split 50、min_samples_leaf 10、max_depth null。每棵树有放回抽取与训练集等长的样本，无放回选固定列，列数截断至可用因子数。节点在当棵树的列子集内按 Gini 划分。信号等于投票为 1 的树数占比。没有校准概率含义。
5. 仅支持 missing_policy 为 propagate。诊断开启时，training_log 给出 trained、reused、insufficient_history、insufficient_samples、single_class，沿用期历史统计对应 fit_date。检查 max_train_label_end 严格早于 fit_date。feature_importance 为不纯度重要性，仅用于解释。执行 RF 预处理时另有 preprocess_diagnostics 记录退化回归。
