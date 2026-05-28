# ASOS Digital Experiments Analysis

## 当大多数实验不显著时怎么办

本项目分析 ASOS 线上实验平台的 78 个真实 A/B 实验，数据粒度为 12 小时累积 checkpoint summary statistics，覆盖 99 个 treatment variant、23,366 条 checkpoint 记录和 381 条可检验 metric series。

项目目标不是只判断单个实验是否显著，而是构建一条更完整的实验分析链路：从 EDA 和 fixed-horizon A/B testing 出发，推进到 Empirical Bayes 先验校准、sequential testing、hierarchical Bayesian modeling 和 expected-loss decision framework，回答一个更贴近业务的问题：当大多数实验的统计信号很弱时，如何从平台级历史中借用信息来改善实验决策。

## 项目亮点

- **SQL + Python 双链路复现**：PostgreSQL 脚本独立生成 final checkpoint 和 fixed-horizon 检验视图，Notebook 从 CSV 独立计算，并保留可选一致性校验。
- **平台级实验诊断**：识别 61 个 single-variant 实验、17 个 multi-arm 实验、396 条 final metric series、15 条方差缺失不可检验 series。
- **经典 A/B testing**：基于 summary statistics 执行 Welch t-test，输出 absolute effect、relative lift、Cohen's d、95% CI、Bonferroni 和 BH/FDR 校正。
- **Empirical Bayes 先验校准**：按 metric 估计历史 effect 分布，用平台级 tau 校准 mSPRT 和 Bayesian 模型。
- **Sequential testing**：在 checkpoint 层计算 naive repeated testing 与 mSPRT，展示 early stopping 和 Type I error control 的差异。
- **Hierarchical Bayesian inference**：用 PyMC 对 381 条可检验 series 建立 metric-level non-centered hierarchical Normal 模型，并输出 R-hat、ESS、HDI 和 posterior probability。
- **决策框架**：把 fixed-horizon、sequential 和 Bayesian posterior 转换为 ship / no_ship / continue / effect_too_small_to_matter / inconclusive / not_testable 建议。

## 核心发现

1. **绝大多数实验效应处于统计噪声量级。** Empirical Bayes 估计出的 standardized tau 分别为 0.0033、0.0030、0.0021、0.0020，均远低于 Cohen's d = 0.01 的极小效应阈值。
2. **多重检验会实质改变结论。** raw p-value 下 105 条 series 显著，BH/FDR 后降为 68 条，Bonferroni 后降为 43 条。
3. **Sequential testing 的效率增益集中在强信号实验。** mSPRT 在 4 个 metric 上分别提前 reject 21、35、19、19 条 series，而 naive repeated testing 提前停止数更高，反映出未校正 peeking 会放大 false positive。
4. **Bayesian 收缩估计能降低小样本过度反应。** hierarchical model 按标准误和平台级 tau 的相对大小收缩单个实验 effect，避免只因偶然显著就做上线决策。
5. **决策输出比显著性标签更可执行。** 最终建议分布为 continue 146、effect_too_small_to_matter 107、ship 64、no_ship 56、not_testable 15、inconclusive 8。

## 可视化示例

![Decision recommendations by metric](outputs/decision_recommendation_by_metric.png)

![Standardized shrinkage by metric](outputs/standardized_shrinkage_by_metric.png)

![VOI trajectory](outputs/voi_trajectory_top_series.png)

## 技术栈

- Python: pandas, numpy, scipy, statsmodels, matplotlib, seaborn
- Bayesian modeling: PyMC, ArviZ
- SQL: PostgreSQL
- Reproducibility: Jupyter Notebook, nbconvert

## 项目结构

```text
data/
  asos_dataset.csv
notebooks/
  asos_digital_experiments_final_zh.ipynb
  asos_eda_abtest_zh.ipynb
  asos_sequential_bayesian_decision_zh.ipynb
outputs/
  final_checkpoints.csv
  abtest_fixed_horizon_results.csv
  sequential_checkpoint_results.csv
  empirical_bayes_priors.csv
  bayesian_hierarchical_results.csv
  decision_recommendations.csv
sql/
  asos_experiment_analysis.sql
scripts/
  build_asos_final_resume_notebook.py
requirements.txt
```

## 复现方式

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

运行最终 Notebook：

```powershell
python scripts\build_asos_final_resume_notebook.py
```

PostgreSQL 脚本可独立运行：

```powershell
psql "<YOUR_DATABASE_URL>" -f sql\asos_experiment_analysis.sql
```

如果配置 `ASOS_DB_URL`，Notebook 会读取 SQL 视图并校验 SQL 与 CSV 独立计算得到的 final checkpoint 是否一致；未配置时会跳过该校验。

## 统计口径

- final checkpoint 按每条实际存在的 `experiment_id + variant_id + metric_id` series 取最大 `time_since_start`，不硬编码 396。
- 方差缺失记录保留在 final checkpoint 中，但标记为 `is_testable = false`，不做填补。
- metric 1 接近 binary-like，但由于样本量达到百万级，主分析统一使用 summary-stat Normal / Welch 框架。
- Bayesian 模型只纳入 final checkpoint 中 `is_testable = true` 的 381 条 series。
- 决策框架用于方法展示，不声称等同 ASOS 内部真实业务规则。
