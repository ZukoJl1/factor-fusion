# Factor Fusion · 股票因子融合

把按日期、股票排列的因子面板合成为可继续研究的截面信号。支持单方法、批量比较和多层组合，可以在 Codex、Python 或命令行中调用同一套算法。

| 方法 | 配置名 | 信号来源 |
| --- | --- | --- |
| 等权 | `equal` | 当期因子等权平均 |
| ICIR | `icir` | 单因子历史 IC 均值与波动之比 |
| 最大 ICIR | `max_icir` | 历史 IC 均值及其时间协方差 |
| 历史因子收益率 | `factor_return` | 逐期截面回归系数 |
| 最大 IC | `max_ic` | 历史平均 IC 和当期因子截面相关矩阵 |
| 主成分分析 | `pca` | 当期第一主成分 |
| 随机森林 | `rf` | 分类树预测为正类的票数占比 |

## 先用合成数据试跑

以下命令在仓库根目录运行，使用 Python 3.12。示例自行生成 76 个月、每月 44 只虚构股票的面板，共 3,344 行。全程在内存中计算，不需要行情文件或 API 密钥。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B examples/quickstart.py
```

运行后可查看七种方法的首个有效日和有效行数。RF 示例要求 72 个有效训练期，使用 73 个形成期的窗口，一期收益严格成熟后第 74 个形成日首次产生信号。最后一期即使尚无收益，也可以参与当期预测。

## 在 Codex 中使用

将本仓库克隆到本地，文件夹名使用 `factor-fusion`。可在技能目录中创建到仓库的链接。以下命令适用于 macOS 或 Linux，仅在目标名称尚未被占用时执行。

```bash
mkdir -p "$HOME/.codex/skills"
ln -s "$PWD" "$HOME/.codex/skills/factor-fusion"
```

在能使用上述依赖的环境中调用。若使用虚拟环境，可在指令中指定仓库下的 `.venv/bin/python`。

> 使用 $factor-fusion，读取我提供的月频原始面板 panel.feather，把 BP、EP、ROE、MOM 做等权和 PCA 融合。保存各方法的信号、合并表、PCA 载荷和逐月覆盖率。

## 用自己的数据

每个日期、股票组合须唯一。保留股票代码前导零，因子列只包含形成日已知的暴露。支持 CSV、Feather、Parquet 和内存 DataFrame。等权和 PCA 可以不提供未来收益，历史方法需要已有的未来收益列。RF 预处理和回归还需要行业与市值字段。

**命令行**　先把 [配置模板](assets/config_template.json) 复制到研究目录，再按实际数据编辑。模板包含全部七种方法，可删除不用的方法。文件路径相对于配置文件所在目录解析。

```bash
cp assets/config_template.json config.json
# 编辑 config.json，指定输入文件、因子、日期、标签和方法。
python -B scripts/run_fusion.py --config config.json
```

**Python**　以下示例要求 panel.feather 中含有 date、Stkcd、BP、EP 和 ROE。

```python
from scripts.run_fusion import run_fusion

result = run_fusion(
    data="panel.feather",
    feature_cols=["BP", "EP", "ROE"],
    method="pca",
    preprocess_mode="standard",
    return_diagnostics=True,
)
print(result.summary)
print(result.signal.head())
print(result.diagnostics["loadings"].head())
```

默认配置在独立的输出目录中保存信号、诊断、运行摘要和配置。每个独立信号文件包含 `date`、`Stkcd`、`sig` 和指定的收益列。使用相同环境、输入文件和已保存的 config.json 可复跑。

## 避免误用

- 原始面板选 `auto`，已按对应方法完成预处理的面板选 `skip`。RF 使用独立预处理分支。
- 历史窗口先截取形成期，再要求全截面最晚标签结束日严格早于预测日期。优先指定真实的 `columns.label_end_col`。仅在完整规则序列上使用 `label_lag` 推断。
- 预热期和不合格样本的信号保留 NaN。随机森林分数表示正类投票占比。项目不生成收益标签、不提供策略回测或投资建议。
- 本地研究数据和导出配置可能含有内部字段及路径。不要将它们提交到仓库。

## 测试

```bash
python -B -m unittest discover -s tests -v
```

独立测试覆盖输入校验、缺失值、标签成熟、未来扰动、多层融合、数值回归、训练与复跑。仓库不含开发阶段的基准 notebook，缺少该文件时会跳过一个包含三项对照的测试类。持有原始基准的维护者可以设置 `FACTOR_FUSION_BASELINE` 指向该文件的绝对路径，测试先校验 SHA-256，再对照函数签名、默认和自定义参数结果。

## 详细说明

[Skill 入口](SKILL.md) · [数据约定](references/data_schema.md) · [预处理](references/preprocessing.md) · [传统方法和 PCA](references/fusion_methods.md) · [随机森林](references/random_forest.md) · [多层与批量示例](references/examples.md)
