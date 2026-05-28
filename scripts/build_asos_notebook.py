# -*- coding: utf-8 -*-
from pathlib import Path

import nbformat as nbf


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "ASOS Digital Experiments (.venv)",
            "language": "python",
            "name": "asos-digital-experiments-venv",
        },
        "language_info": {
            "name": "python",
            "version": "3.13",
        },
    }

    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# ASOS Digital Experiments：EDA 与经典 A/B Testing

本 Notebook 是第一阶段分析产物：从 `data/asos_dataset.csv` 独立读取数据，完成实验结构 EDA、checkpoint 质量诊断、metric 类型诊断、final checkpoint 抽取、fixed-horizon Welch t-test、多重检验校正，并导出后续可复用的 CSV 与图表。

本阶段暂不做 PyMC、Sequential Testing、Expected Loss、VOI。核心原则是：`final checkpoint` 保留所有实际存在的 series；Welch t-test 只对具备 `count/mean/variance` 的记录计算，不填补缺失方差。"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from pathlib import Path
import os

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option("display.max_columns", 80)
pd.set_option("display.width", 160)
sns.set_theme(style="whitegrid", palette="Set2")

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "data" / "asos_dataset.csv").exists() and (PROJECT_ROOT.parent / "data" / "asos_dataset.csv").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
DATA_PATH = PROJECT_ROOT / "data" / "asos_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

ALPHA = 0.05
print(f"project_root = {PROJECT_ROOT}")
print(f"data_path exists = {DATA_PATH.exists()}")"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. 读取前 500 行并理解字段

数据不是用户级明细，而是线上实验在不同 checkpoint 的累计 summary statistics。每一行代表一个 `experiment_id + variant_id + metric_id + time_since_start` 的累计观察结果。"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """first_500 = pd.read_csv(DATA_PATH, nrows=500)
df = pd.read_csv(DATA_PATH)

key_cols = ["experiment_id", "variant_id", "metric_id"]
num_cols = ["time_since_start", "count_c", "count_t", "mean_c", "mean_t", "variance_c", "variance_t"]

for col in ["variant_id", "metric_id"]:
    df[col] = df[col].astype("int64")
    first_500[col] = first_500[col].astype("int64")
for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")
    first_500[col] = pd.to_numeric(first_500[col], errors="coerce")

df["original_row_id"] = np.arange(len(df), dtype="int64")
df["series_key"] = (
    df["experiment_id"].astype(str)
    + "|" + df["variant_id"].astype(str)
    + "|" + df["metric_id"].astype(str)
)

print("前500行 shape:", first_500.shape)
print("全量 shape:", df.shape)
print("列名:", list(first_500.columns))
display(first_500.head())"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """field_notes = pd.DataFrame(
    [
        ("experiment_id", "实验 ID；同一个实验可能有多个 treatment variant"),
        ("variant_id", "treatment variant ID；control 已汇总在 *_c 字段中"),
        ("metric_id", "指标 ID；本数据集中有 4 个 metric"),
        ("time_since_start", "实验开始后的累计时间 checkpoint"),
        ("count_c", "control 组累计样本量"),
        ("count_t", "treatment 组累计样本量"),
        ("mean_c", "control 组累计均值"),
        ("mean_t", "treatment 组累计均值"),
        ("variance_c", "control 组累计样本方差；可能缺失"),
        ("variance_t", "treatment 组累计样本方差；可能缺失"),
    ],
    columns=["field", "meaning"],
)
display(field_notes)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. 全量 EDA：实验结构与数据质量

这里先确认实验数、实验-变体数、metric 数、series 数、方差缺失和 multi-arm 实验分布。后续 PyMC 层级模型是否以 `experiment`、`experiment-variant` 或两层结构建模，需要依赖这一节的结果。"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """basic_summary = pd.Series(
    {
        "rows": len(df),
        "experiments": df["experiment_id"].nunique(),
        "experiment_variants": df[["experiment_id", "variant_id"]].drop_duplicates().shape[0],
        "metrics": df["metric_id"].nunique(),
        "series": df[key_cols].drop_duplicates().shape[0],
        "missing_variance_c_rows": int(df["variance_c"].isna().sum()),
        "missing_variance_t_rows": int(df["variance_t"].isna().sum()),
    },
    name="value",
).to_frame()
display(basic_summary)

missing_by_col = df.drop(columns=["series_key", "original_row_id"]).isna().sum().to_frame("missing_rows")
missing_by_col["missing_rate"] = missing_by_col["missing_rows"] / len(df)
display(missing_by_col)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """series_profile = (
    df.groupby(key_cols, as_index=False)
    .agg(
        checkpoint_count=("time_since_start", "size"),
        min_time_since_start=("time_since_start", "min"),
        max_time_since_start=("time_since_start", "max"),
        first_count_c=("count_c", "first"),
        final_count_c=("count_c", "last"),
        first_count_t=("count_t", "first"),
        final_count_t=("count_t", "last"),
        missing_variance_c_rows=("variance_c", lambda s: int(s.isna().sum())),
        missing_variance_t_rows=("variance_t", lambda s: int(s.isna().sum())),
    )
)

experiment_structure = (
    df.groupby("experiment_id")
    .agg(
        variant_count=("variant_id", "nunique"),
        metric_count=("metric_id", "nunique"),
        checkpoint_rows=("time_since_start", "size"),
        min_time_since_start=("time_since_start", "min"),
        max_time_since_start=("time_since_start", "max"),
    )
    .reset_index()
)
series_count = series_profile.groupby("experiment_id").size().rename("series_count").reset_index()
experiment_structure = experiment_structure.merge(series_count, on="experiment_id", how="left")
experiment_structure["is_multi_arm"] = experiment_structure["variant_count"] > 1
experiment_structure.to_csv(OUTPUT_DIR / "experiment_structure.csv", index=False)

display(experiment_structure.head(10))
display(
    experiment_structure["variant_count"]
    .value_counts()
    .sort_index()
    .rename_axis("variant_count")
    .reset_index(name="experiment_count")
)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """metric_profile = (
    df.groupby("metric_id")
    .agg(
        checkpoint_rows=("metric_id", "size"),
        experiment_count=("experiment_id", "nunique"),
        experiment_variant_count=("series_key", "nunique"),
        min_mean_c=("mean_c", "min"),
        max_mean_c=("mean_c", "max"),
        min_mean_t=("mean_t", "min"),
        max_mean_t=("mean_t", "max"),
        median_count_c=("count_c", "median"),
        median_count_t=("count_t", "median"),
        missing_variance_c_rows=("variance_c", lambda s: int(s.isna().sum())),
        missing_variance_t_rows=("variance_t", lambda s: int(s.isna().sum())),
    )
    .reset_index()
)
display(metric_profile)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Checkpoint 时间序列质量诊断

对同一 `experiment_id + variant_id + metric_id`，检查三类问题：重复 checkpoint、时间非递增、control/treatment 样本量下降。这里按 CSV 原始行顺序判断序列是否递增，避免先排序后掩盖原始顺序问题。"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """ordered = df.sort_values(key_cols + ["original_row_id"]).copy()
ordered["prev_time_since_start"] = ordered.groupby(key_cols)["time_since_start"].shift(1)
ordered["prev_count_c"] = ordered.groupby(key_cols)["count_c"].shift(1)
ordered["prev_count_t"] = ordered.groupby(key_cols)["count_t"].shift(1)
ordered["duplicate_time_row"] = ordered.duplicated(key_cols + ["time_since_start"], keep=False)
ordered["non_increasing_time_row"] = (
    ordered["prev_time_since_start"].notna()
    & (ordered["time_since_start"] <= ordered["prev_time_since_start"])
)
ordered["count_c_decrease_row"] = ordered["prev_count_c"].notna() & (ordered["count_c"] < ordered["prev_count_c"])
ordered["count_t_decrease_row"] = ordered["prev_count_t"].notna() & (ordered["count_t"] < ordered["prev_count_t"])

checkpoint_quality = (
    ordered.groupby(key_cols)
    .agg(
        checkpoint_count=("time_since_start", "size"),
        min_time_since_start=("time_since_start", "min"),
        max_time_since_start=("time_since_start", "max"),
        duplicate_checkpoint_rows=("duplicate_time_row", "sum"),
        non_increasing_time_rows=("non_increasing_time_row", "sum"),
        count_c_decrease_rows=("count_c_decrease_row", "sum"),
        count_t_decrease_rows=("count_t_decrease_row", "sum"),
    )
    .reset_index()
)
for col in ["duplicate_checkpoint_rows", "non_increasing_time_rows", "count_c_decrease_rows", "count_t_decrease_rows"]:
    checkpoint_quality[col] = checkpoint_quality[col].astype("int64")
checkpoint_quality["has_duplicate_checkpoint"] = checkpoint_quality["duplicate_checkpoint_rows"] > 0
checkpoint_quality["has_non_increasing_time"] = checkpoint_quality["non_increasing_time_rows"] > 0
checkpoint_quality["has_count_c_decrease"] = checkpoint_quality["count_c_decrease_rows"] > 0
checkpoint_quality["has_count_t_decrease"] = checkpoint_quality["count_t_decrease_rows"] > 0
checkpoint_quality.to_csv(OUTPUT_DIR / "checkpoint_quality.csv", index=False)

quality_summary = checkpoint_quality[[
    "has_duplicate_checkpoint",
    "has_non_increasing_time",
    "has_count_c_decrease",
    "has_count_t_decrease",
]].sum().to_frame("affected_series")
display(quality_summary)
display(checkpoint_quality.head())"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. Metric 类型诊断

第一阶段不直接切换到 proportion z-test 或 Beta-Binomial。这里只判断每个 metric 是否具备 binary-like 特征：均值大多落在 `[0, 1]`，且方差接近 `p(1-p)`。这个诊断用于后续决定是否单独处理某些指标。"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """metric_diag = df.copy()
metric_diag["mean_c_in_01"] = metric_diag["mean_c"].between(0, 1, inclusive="both")
metric_diag["mean_t_in_01"] = metric_diag["mean_t"].between(0, 1, inclusive="both")
metric_diag["bernoulli_var_c"] = metric_diag["mean_c"] * (1 - metric_diag["mean_c"])
metric_diag["bernoulli_var_t"] = metric_diag["mean_t"] * (1 - metric_diag["mean_t"])
metric_diag["variance_gap_c"] = np.where(
    metric_diag["bernoulli_var_c"].abs() > 1e-12,
    (metric_diag["variance_c"] - metric_diag["bernoulli_var_c"]).abs() / metric_diag["bernoulli_var_c"].abs(),
    np.nan,
)
metric_diag["variance_gap_t"] = np.where(
    metric_diag["bernoulli_var_t"].abs() > 1e-12,
    (metric_diag["variance_t"] - metric_diag["bernoulli_var_t"]).abs() / metric_diag["bernoulli_var_t"].abs(),
    np.nan,
)

metric_type_diagnostic = (
    metric_diag.groupby("metric_id")
    .agg(
        mean_c_in_01_rate=("mean_c_in_01", "mean"),
        mean_t_in_01_rate=("mean_t_in_01", "mean"),
        median_variance_gap_c=("variance_gap_c", "median"),
        median_variance_gap_t=("variance_gap_t", "median"),
        max_mean_c=("mean_c", "max"),
        max_mean_t=("mean_t", "max"),
    )
    .reset_index()
)
metric_type_diagnostic["binary_like"] = (
    (metric_type_diagnostic["mean_c_in_01_rate"] >= 0.95)
    & (metric_type_diagnostic["mean_t_in_01_rate"] >= 0.95)
    & (metric_type_diagnostic["median_variance_gap_c"] <= 0.05)
    & (metric_type_diagnostic["median_variance_gap_t"] <= 0.05)
)
display(metric_type_diagnostic)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 5. Final checkpoint 与 Welch t-test

Welch t-test 的适用前提：输入是两组独立样本的 summary statistics；每组至少有 `count`、`mean`、`variance`；样本量足够大时用 t 近似做推断；不要求两组方差相等。

方差缺失时：final checkpoint 保留该记录；检验结果保留该 key，但 `is_testable = False`，不计算 SE、t-stat、p-value、CI、Cohen's d 和多重检验字段。"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """final_checkpoints = (
    df.sort_values(key_cols + ["time_since_start", "original_row_id"])
    .groupby(key_cols, as_index=False)
    .tail(1)
    .drop(columns=["original_row_id", "series_key"])
    .sort_values(key_cols)
    .reset_index(drop=True)
)
final_checkpoints.to_csv(OUTPUT_DIR / "final_checkpoints.csv", index=False)

expected_series_count = df[key_cols].drop_duplicates().shape[0]
assert len(final_checkpoints) == expected_series_count

abtest = final_checkpoints.copy()
abtest = abtest.merge(
    experiment_structure[["experiment_id", "variant_count", "is_multi_arm"]],
    on="experiment_id",
    how="left",
)
abtest["absolute_effect"] = abtest["mean_t"] - abtest["mean_c"]
abtest["relative_lift"] = np.where(
    abtest["mean_c"] != 0,
    abtest["absolute_effect"] / abtest["mean_c"],
    np.nan,
)
abtest["is_testable"] = (
    abtest["variance_c"].notna()
    & abtest["variance_t"].notna()
    & (abtest["count_c"] > 1)
    & (abtest["count_t"] > 1)
    & (abtest["variance_c"] >= 0)
    & (abtest["variance_t"] >= 0)
)

for col in [
    "standard_error", "t_stat", "welch_df", "ci95_low", "ci95_high",
    "p_value", "pooled_sd", "cohens_d", "standardized_effect",
]:
    abtest[col] = np.nan

mask = abtest["is_testable"]
vc = abtest.loc[mask, "variance_c"]
vt = abtest.loc[mask, "variance_t"]
nc = abtest.loc[mask, "count_c"]
nt = abtest.loc[mask, "count_t"]
effect = abtest.loc[mask, "absolute_effect"]

se = np.sqrt(vc / nc + vt / nt)
df_num = (vc / nc + vt / nt) ** 2
df_den = ((vc / nc) ** 2 / (nc - 1)) + ((vt / nt) ** 2 / (nt - 1))
welch_df = df_num / df_den
pooled_sd = np.sqrt(((nc - 1) * vc + (nt - 1) * vt) / (nc + nt - 2))
valid_calc = (se > 0) & (welch_df > 0) & np.isfinite(welch_df)

idx = se.index[valid_calc]
abtest.loc[idx, "standard_error"] = se.loc[idx]
abtest.loc[idx, "t_stat"] = effect.loc[idx] / se.loc[idx]
abtest.loc[idx, "welch_df"] = welch_df.loc[idx]
t_crit = pd.Series(stats.t.ppf(1 - ALPHA / 2, welch_df.loc[idx]), index=idx)
abtest.loc[idx, "ci95_low"] = effect.loc[idx] - t_crit * se.loc[idx]
abtest.loc[idx, "ci95_high"] = effect.loc[idx] + t_crit * se.loc[idx]
abtest.loc[idx, "p_value"] = 2 * stats.t.sf(np.abs(abtest.loc[idx, "t_stat"]), welch_df.loc[idx])
abtest.loc[idx, "pooled_sd"] = pooled_sd.loc[idx]
abtest.loc[idx, "cohens_d"] = np.where(pooled_sd.loc[idx] > 0, effect.loc[idx] / pooled_sd.loc[idx], np.nan)
abtest.loc[idx, "standardized_effect"] = abtest.loc[idx, "cohens_d"]

abtest["is_testable"] = abtest["is_testable"] & abtest["p_value"].notna()

display(final_checkpoints.head())
display(abtest[["experiment_id", "variant_id", "metric_id", "is_testable", "absolute_effect", "relative_lift", "standard_error", "p_value", "cohens_d"]].head())
print("final checkpoint 行数:", len(final_checkpoints))
print("可检验行数:", int(abtest["is_testable"].sum()))
print("不可检验行数:", int((~abtest["is_testable"]).sum()))"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# 方差缺失必须保留在 final checkpoint 中，并在检验表标为不可检验。
variance_missing_final = final_checkpoints[final_checkpoints["variance_c"].isna() | final_checkpoints["variance_t"].isna()].copy()
if len(variance_missing_final) > 0:
    missing_keys = variance_missing_final[key_cols]
    check_missing = missing_keys.merge(abtest[key_cols + ["is_testable"]], on=key_cols, how="left")
    assert not check_missing["is_testable"].fillna(False).any()

print("final checkpoint 中方差缺失记录数:", len(variance_missing_final))
display(variance_missing_final.head())"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 6. 多重检验校正

只对 `is_testable = True` 的记录做 Bonferroni 和 Benjamini-Hochberg FDR 校正，同时输出全局校正与按 `metric_id` 分组校正。"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """for col in [
    "p_value_bonferroni_global", "reject_bonferroni_global",
    "p_value_bh_global", "reject_bh_global",
    "p_value_bonferroni_by_metric", "reject_bonferroni_by_metric",
    "p_value_bh_by_metric", "reject_bh_by_metric",
]:
    abtest[col] = pd.NA

testable_idx = abtest.index[abtest["is_testable"]].to_numpy()
if len(testable_idx) > 0:
    pvals = abtest.loc[testable_idx, "p_value"].astype(float).to_numpy()
    reject_bonf, p_bonf, _, _ = multipletests(pvals, alpha=ALPHA, method="bonferroni")
    reject_bh, p_bh, _, _ = multipletests(pvals, alpha=ALPHA, method="fdr_bh")
    abtest.loc[testable_idx, "p_value_bonferroni_global"] = p_bonf
    abtest.loc[testable_idx, "reject_bonferroni_global"] = reject_bonf
    abtest.loc[testable_idx, "p_value_bh_global"] = p_bh
    abtest.loc[testable_idx, "reject_bh_global"] = reject_bh

for metric_id, group in abtest[abtest["is_testable"]].groupby("metric_id"):
    idx = group.index.to_numpy()
    pvals = group["p_value"].astype(float).to_numpy()
    reject_bonf, p_bonf, _, _ = multipletests(pvals, alpha=ALPHA, method="bonferroni")
    reject_bh, p_bh, _, _ = multipletests(pvals, alpha=ALPHA, method="fdr_bh")
    abtest.loc[idx, "p_value_bonferroni_by_metric"] = p_bonf
    abtest.loc[idx, "reject_bonferroni_by_metric"] = reject_bonf
    abtest.loc[idx, "p_value_bh_by_metric"] = p_bh
    abtest.loc[idx, "reject_bh_by_metric"] = reject_bh

abtest.to_csv(OUTPUT_DIR / "abtest_fixed_horizon_results.csv", index=False)

sig_summary = pd.DataFrame(
    {
        "raw_p_lt_005": [int((abtest["p_value"].astype(float) < ALPHA).sum(skipna=True))],
        "bonferroni_global_reject": [int(pd.Series(abtest["reject_bonferroni_global"]).fillna(False).sum())],
        "bh_global_reject": [int(pd.Series(abtest["reject_bh_global"]).fillna(False).sum())],
    }
)
display(sig_summary)
display(
    abtest.groupby("metric_id")
    .agg(
        final_checkpoint_rows=("metric_id", "size"),
        testable_rows=("is_testable", "sum"),
        raw_significant=("p_value", lambda s: int((s.astype(float) < ALPHA).sum(skipna=True))),
    )
    .reset_index()
)"""
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 7. 核心图表导出"))

    cells.append(
        nbf.v4.new_code_cell(
            """plt.figure(figsize=(7, 4))
sns.countplot(data=experiment_structure, x="variant_count", color="#4C78A8")
plt.title("Experiment count by number of treatment variants")
plt.xlabel("variant_count")
plt.ylabel("experiment_count")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "variant_count_distribution.png", dpi=160)
plt.show()

plt.figure(figsize=(7, 4))
sns.histplot(experiment_structure["max_time_since_start"], bins=24, color="#F58518")
plt.title("Experiment final duration distribution")
plt.xlabel("max_time_since_start")
plt.ylabel("experiment_count")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "experiment_duration_distribution.png", dpi=160)
plt.show()

plt.figure(figsize=(8, 4))
sns.boxplot(data=series_profile, x="metric_id", y="max_time_since_start")
plt.title("Series duration by metric")
plt.xlabel("metric_id")
plt.ylabel("max_time_since_start")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "series_duration_by_metric.png", dpi=160)
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """plot_df = abtest[abtest["is_testable"]].copy()

plt.figure(figsize=(8, 4))
sns.histplot(data=plot_df, x="cohens_d", hue="metric_id", bins=40, element="step", common_norm=False)
plt.title("Fixed-horizon Cohen's d distribution")
plt.xlabel("cohens_d")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "cohens_d_distribution.png", dpi=160)
plt.show()

plt.figure(figsize=(8, 4))
sns.histplot(data=plot_df, x="relative_lift", hue="metric_id", bins=40, element="step", common_norm=False)
plt.title("Relative lift distribution")
plt.xlabel("relative_lift")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "relative_lift_distribution.png", dpi=160)
plt.show()

plt.figure(figsize=(7, 4))
sns.histplot(plot_df["p_value"], bins=30, color="#54A24B")
plt.axvline(ALPHA, color="black", linestyle="--", linewidth=1)
plt.title("Raw p-value distribution")
plt.xlabel("p_value")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "p_value_distribution.png", dpi=160)
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """quality_plot = checkpoint_quality[[
    "has_duplicate_checkpoint",
    "has_non_increasing_time",
    "has_count_c_decrease",
    "has_count_t_decrease",
]].sum().rename_axis("quality_flag").reset_index(name="affected_series")

plt.figure(figsize=(8, 4))
sns.barplot(data=quality_plot, x="quality_flag", y="affected_series", color="#B279A2")
plt.xticks(rotation=20, ha="right")
plt.title("Checkpoint quality flags")
plt.xlabel("")
plt.ylabel("affected_series")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "checkpoint_quality_flags.png", dpi=160)
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 8. SQL / Notebook final checkpoint 一致性校验

Notebook 从 CSV 独立计算。若环境变量 `ASOS_DB_URL` 已配置，下面会读取 PostgreSQL 视图 `v_asos_final_checkpoints`，并与 Notebook 结果按 key 和核心数值列校验一致性。若未配置，本单元不会失败，只会说明校验未运行。"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """db_url = os.getenv("ASOS_DB_URL")
if not db_url:
    print("ASOS_DB_URL 未配置：跳过 SQL / Notebook 一致性校验。")
else:
    from sqlalchemy import create_engine
    engine = create_engine(db_url)
    sql_final = pd.read_sql("SELECT * FROM v_asos_final_checkpoints", engine)
    for col in ["variant_id", "metric_id"]:
        sql_final[col] = sql_final[col].astype("int64")
    for col in num_cols:
        sql_final[col] = pd.to_numeric(sql_final[col], errors="coerce")

    nb_final = final_checkpoints[key_cols + num_cols].sort_values(key_cols).reset_index(drop=True)
    sql_final = sql_final[key_cols + num_cols].sort_values(key_cols).reset_index(drop=True)

    assert len(nb_final) == len(sql_final), (len(nb_final), len(sql_final))
    assert nb_final[key_cols].equals(sql_final[key_cols])
    for col in num_cols:
        assert np.allclose(nb_final[col], sql_final[col], equal_nan=True), col
    print("SQL / Notebook final checkpoint 一致性校验通过。")"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 9. 第一阶段结论入口

本阶段输出已经覆盖第二阶段建模所需的基础证据：实验-变体结构、multi-arm 标记、checkpoint 质量、metric 类型诊断、final fixed-horizon effect、relative lift、standard error、Cohen's d 和多重检验结果。

第二阶段再基于这些结果决定：PyMC 层级单位、4 个 metric 是否联合建模、sequential testing 的 stopping rule、Expected Loss 和 VOI 的阈值设计。"""
        )
    )

    nb["cells"] = cells
    Path("notebooks").mkdir(exist_ok=True)
    nbf.write(nb, "notebooks/asos_eda_abtest_zh.ipynb")


if __name__ == "__main__":
    main()
