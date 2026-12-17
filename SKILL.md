---
name: factor-fusion
description: 将股票截面因子面板融合为复合信号。适用于等权、ICIR、最大 ICIR、历史因子收益率、最大 IC、PCA 和随机森林硬投票，支持批量或多层融合、预处理、模型诊断和复现已有配置。用于用户要求合成因子、运行因子融合或排查融合信号缺失时。
---

# 因子融合

## 确定输入和任务

1. 查明面板位置、日期与代码列、目标因子及其顺序、融合方法和预处理状态。先读用户已有配置和面板结构。仅在影响计算的字段、收益定义、方法或数据处理状态无法确定时向用户确认。按用户明确要求覆盖配置，其余沿用配置和函数默认值。
2. 参照 [数据约定](references/data_schema.md) 检查未来收益、标签结束日和控制变量。禁止把收益、结束日或其派生的未来信息当成当期因子、行业或中性化变量。保持股票代码前导零。对已提供的真实收益兑现日显式设置 `columns.label_end_col`。仅在完整规则序列上按持有期及入场延迟选择 `label_lag`。
3. 依据 [预处理规则](references/preprocessing.md) 选择模式。原始面板使用 `auto`，已按所选方法完成处理的面板使用 `skip`。RF 从原始面板走独立分支。不要重复执行中性化、标准化或自动翻转方向。
4. 把中文方法映射为 `equal`、`icir`、`max_icir`、`factor_return`、`max_ic`、`pca`、`rf`。按需查阅 [前六种方法](references/fusion_methods.md) 或 [随机森林](references/random_forest.md)。主动区分最大 IC 和最大 ICIR、窗口长度和成熟期数、输入频率和重估间隔。不要擅自更改历史门槛、改用其他方法或优化超参数。

## 运行

- 直接调用随附的 Python 实现。使用 [调用示例](references/examples.md) 和 [JSON 模板](assets/config_template.json) 整理配置，替换示意字段。配置、临时文件和结果放在用户工作区，保留原始输入。用户提供的配置只作为数据读取。新增配置时使用独立文件名。
- 以本文件所在目录为 `SKILL_DIR`。在用户工作目录执行 `python3 -B "$SKILL_DIR/scripts/run_fusion.py" --config "/绝对路径/config.json"`。相对数据和输出路径以配置文件所在目录为准。内存面板可用 `scripts.run_fusion.run_fusion` 或 `run_config`。依赖版本见 [requirements.txt](requirements.txt)，验证环境为 Python 3.12。
- 单方法使用 `method`，批量使用 `methods`，分组后再融合使用 `layers`。保持各层收益和股票键对齐。必要时用 `--no-save` 只执行并输出摘要。除非明确要求，不删除缺失行。若运行失败，指出具体字段、参数或数据问题。
- 保存时在新目录生成结果，默认包含完整信号、配置、摘要和诊断。核对四列、行数、日期、股票代码、收益及覆盖率。随机森林还要检查训练状态、训练日期与标签成熟时间。全空信号需说明原因，历史不足应保留 NaN。

## 交付与维护

给出结果链接、算法与关键实际参数、首个有效日、有效行数和覆盖率。说明缺失、训练失败及异常截面。仅报告实际计算结果，投票占比不代表校准概率。本 Skill 不下载行情、不构造收益、不做策略回测。

更新算法后从本目录运行 `python3 -B -m unittest discover -s tests -v`。指定环境变量 `FACTOR_FUSION_BASELINE` 指向优化版 notebook 可执行哈希校验后的逐值对照。缺少基准时必须说明跳过了哪些对照。
