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
            """# ASOS Digital Experiments：Sequential Testing、Hierarchical Bayesian 与决策框架

本 Notebook 是第二阶段分析产物，建立在第一阶段的 EDA 与 fixed-horizon A/B testing 结果之上。目标是把线上实验从“最终点显著性判断”推进到“checkpoint 级监控、经验贝叶斯尺度校准、PyMC 层级后验和 per-experiment 决策建议”。

核心口径保持不变：`final checkpoint` 保留所有实际存在的 series；依赖方差的统计推断只使用 `is_testable = true` 的记录；不对缺失 variance 做插补。"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from pathlib import Path
import warnings

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 120)
pd.set_option("display.width", 180)
sns.set_theme(style="whitegrid", palette="Set2")

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "data" / "asos_dataset.csv").exists() and (PROJECT_ROOT.parent / "data" / "asos_dataset.csv").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent

DATA_PATH = PROJECT_ROOT / "data" / "asos_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

KEY_COLS = ["experiment_id", "variant_id", "metric_id"]
NUM_COLS = ["time_since_start", "count_c", "count_t", "mean_c", "mean_t", "variance_c", "variance_t"]
QUALITY_COLS = [
    "has_duplicate_checkpoint",
    "has_non_increasing_time",
    "has_count_c_decrease",
    "has_count_t_decrease",
]
ALPHA = 0.05
VOI_THRESHOLD = 0.002
VOI_THRESHOLDS = [0.001, 0.002, 0.005]
RANDOM_SEED = 20260528

print("project_root =", PROJECT_ROOT)
print("pymc =", pm.__version__)
print("arviz =", az.__version__)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. 读取第一阶段产物并确认分析基准

第二阶段使用第一阶段已经生成的 `final_checkpoints.csv`、`abtest_fixed_horizon_results.csv` 和 `checkpoint_quality.csv`。这里再次验证：final rows 与实际 series 数一致；Bayesian 和 sequential 只进入可检验样本。"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """raw = pd.read_csv(DATA_PATH)
final_checkpoints = pd.read_csv(OUTPUT_DIR / "final_checkpoints.csv")
abtest = pd.read_csv(OUTPUT_DIR / "abtest_fixed_horizon_results.csv")
checkpoint_quality = pd.read_csv(OUTPUT_DIR / "checkpoint_quality.csv")

for frame in [raw, final_checkpoints, abtest, checkpoint_quality]:
    for col in ["variant_id", "metric_id"]:
        if col in frame.columns:
            frame[col] = frame[col].astype("int64")
    for col in NUM_COLS:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")

actual_series_count = raw[KEY_COLS].drop_duplicates().shape[0]
assert len(final_checkpoints) == actual_series_count
assert len(abtest) == len(final_checkpoints)

quality_key = checkpoint_quality[KEY_COLS + QUALITY_COLS]
abtest = abtest.merge(quality_key, on=KEY_COLS, how="left")

summary = pd.Series(
    {
        "raw_rows": len(raw),
        "actual_series": actual_series_count,
        "final_rows": len(final_checkpoints),
        "fixed_horizon_rows": len(abtest),
        "fixed_horizon_testable_rows": int(abtest["is_testable"].sum()),
        "fixed_horizon_untestable_rows": int((~abtest["is_testable"]).sum()),
        "series_with_count_t_decrease": int(checkpoint_quality["has_count_t_decrease"].sum()),
    },
    name="value",
).to_frame()
display(summary)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Empirical Bayes prior calibration

按 metric 使用 final checkpoint 的 fixed-horizon effect 和 standard error 估计历史效果分布。`tau_sq_eb = max(var(final_effect) - mean(final_se^2), small_floor)`，用于 mSPRT 的尺度和 PyMC 的先验尺度参考。"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def estimate_metric_priors(testable_final: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric_id, group in testable_final.groupby("metric_id"):
        effect = group["absolute_effect"].astype(float)
        se = group["standard_error"].astype(float)
        effect_var = float(effect.var(ddof=1))
        mean_se_sq = float((se**2).mean())
        raw_tau_sq = effect_var - mean_se_sq
        floor = max(effect_var * 1e-6, 1e-12)
        tau_sq_eb = max(raw_tau_sq, floor)
        rows.append(
            {
                "metric_id": int(metric_id),
                "n_testable_final": int(len(group)),
                "mu_eb": float(effect.mean()),
                "effect_var": effect_var,
                "mean_standard_error_sq": mean_se_sq,
                "tau_sq_raw": raw_tau_sq,
                "tau_sq_eb": tau_sq_eb,
                "tau_eb": float(np.sqrt(tau_sq_eb)),
                "tau_floor_used": bool(raw_tau_sq < floor),
            }
        )
    return pd.DataFrame(rows).sort_values("metric_id").reset_index(drop=True)

testable_final = abtest[abtest["is_testable"]].copy()
empirical_bayes_priors = estimate_metric_priors(testable_final)
empirical_bayes_priors.to_csv(OUTPUT_DIR / "empirical_bayes_priors.csv", index=False)
display(empirical_bayes_priors)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Checkpoint-level sequential testing

checkpoint 层只使用 variance 完整、count > 1、variance >= 0 的行。每个可用 checkpoint 计算 naive Welch p-value 和 mSPRT p-value；mSPRT 的 `tau_sq` 使用上一步按 metric 校准的 empirical Bayes 尺度。"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """raw_ordered = raw.copy()
raw_ordered["original_row_id"] = np.arange(len(raw_ordered), dtype="int64")
raw_ordered["is_checkpoint_testable"] = (
    raw_ordered["variance_c"].notna()
    & raw_ordered["variance_t"].notna()
    & (raw_ordered["count_c"] > 1)
    & (raw_ordered["count_t"] > 1)
    & (raw_ordered["variance_c"] >= 0)
    & (raw_ordered["variance_t"] >= 0)
)

sequential = raw_ordered[raw_ordered["is_checkpoint_testable"]].copy()
sequential = sequential.merge(quality_key, on=KEY_COLS, how="left")
sequential = sequential.merge(empirical_bayes_priors[["metric_id", "tau_sq_eb", "tau_eb", "mu_eb"]], on="metric_id", how="left")

sequential["absolute_effect"] = sequential["mean_t"] - sequential["mean_c"]
sequential["relative_lift"] = np.where(
    sequential["mean_c"] != 0,
    sequential["absolute_effect"] / sequential["mean_c"],
    np.nan,
)
sequential["standard_error"] = np.sqrt(
    sequential["variance_c"] / sequential["count_c"] + sequential["variance_t"] / sequential["count_t"]
)
df_num = (sequential["variance_c"] / sequential["count_c"] + sequential["variance_t"] / sequential["count_t"]) ** 2
df_den = (
    (sequential["variance_c"] / sequential["count_c"]) ** 2 / (sequential["count_c"] - 1)
    + (sequential["variance_t"] / sequential["count_t"]) ** 2 / (sequential["count_t"] - 1)
)
sequential["welch_df"] = df_num / df_den
sequential["t_stat"] = sequential["absolute_effect"] / sequential["standard_error"]
sequential["naive_p_value"] = 2 * stats.t.sf(np.abs(sequential["t_stat"]), sequential["welch_df"])

count_mean = 2 / (1 / sequential["count_c"] + 1 / sequential["count_t"])
variance_sum = sequential["variance_c"] + sequential["variance_t"]
tau_sq = sequential["tau_sq_eb"]
denominator = variance_sum + count_mean * tau_sq
log_msprt_stat = (
    0.5 * np.log(variance_sum / denominator)
    + (count_mean**2 * tau_sq * sequential["absolute_effect"] ** 2)
    / (2 * variance_sum * denominator)
)
log_msprt_stat = np.clip(log_msprt_stat, -700, 700)
msprt_stat = np.exp(log_msprt_stat)
sequential["msprt_statistic"] = msprt_stat
sequential["msprt_p_value"] = 1 / np.maximum(1, msprt_stat)

sequential = sequential.sort_values(KEY_COLS + ["time_since_start", "original_row_id"]).reset_index(drop=True)
sequential.to_csv(OUTPUT_DIR / "sequential_checkpoint_results.csv", index=False)

expected_checkpoint_rows = int(raw_ordered["is_checkpoint_testable"].sum())
assert len(sequential) == expected_checkpoint_rows
print("checkpoint 层可检验行数:", len(sequential))
display(sequential.head())"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def first_stop(group: pd.DataFrame, p_col: str) -> pd.Series:
    hit = group[group[p_col] <= ALPHA].head(1)
    if hit.empty:
        return pd.Series({"stopped": False, "first_stop_time": np.nan, "first_stop_checkpoint_index": np.nan, "first_stop_p_value": np.nan})
    row = hit.iloc[0]
    return pd.Series(
        {
            "stopped": True,
            "first_stop_time": row["time_since_start"],
            "first_stop_checkpoint_index": int(group.index.get_loc(row.name) + 1),
            "first_stop_p_value": row[p_col],
        }
    )

final_time = final_checkpoints[KEY_COLS + ["time_since_start"]].rename(columns={"time_since_start": "final_time_since_start"})
start_time = raw.groupby(KEY_COLS, as_index=False)["time_since_start"].min().rename(columns={"time_since_start": "first_time_since_start"})
testable_counts = sequential.groupby(KEY_COLS, as_index=False).size().rename(columns={"size": "testable_checkpoint_count"})

naive_stop = (
    sequential.groupby(KEY_COLS, group_keys=False)
    .apply(lambda g: first_stop(g.reset_index(drop=True), "naive_p_value"), include_groups=False)
    .reset_index()
    .rename(
        columns={
            "stopped": "naive_stopped",
            "first_stop_time": "naive_first_stop_time",
            "first_stop_checkpoint_index": "naive_first_stop_checkpoint_index",
            "first_stop_p_value": "naive_first_stop_p_value",
        }
    )
)
msprt_stop = (
    sequential.groupby(KEY_COLS, group_keys=False)
    .apply(lambda g: first_stop(g.reset_index(drop=True), "msprt_p_value"), include_groups=False)
    .reset_index()
    .rename(
        columns={
            "stopped": "msprt_stopped",
            "first_stop_time": "msprt_first_stop_time",
            "first_stop_checkpoint_index": "msprt_first_stop_checkpoint_index",
            "first_stop_p_value": "msprt_first_stop_p_value",
        }
    )
)

final_p = (
    sequential.sort_values(KEY_COLS + ["time_since_start"])
    .groupby(KEY_COLS, as_index=False)
    .tail(1)[KEY_COLS + ["naive_p_value", "msprt_p_value"]]
    .rename(columns={"naive_p_value": "final_naive_p_value", "msprt_p_value": "final_msprt_p_value"})
)

sequential_stopping_summary = (
    final_time.merge(start_time, on=KEY_COLS, how="left")
    .merge(testable_counts, on=KEY_COLS, how="left")
    .merge(naive_stop, on=KEY_COLS, how="left")
    .merge(msprt_stop, on=KEY_COLS, how="left")
    .merge(final_p, on=KEY_COLS, how="left")
    .merge(quality_key, on=KEY_COLS, how="left")
)
for col in ["naive_stopped", "msprt_stopped"]:
    sequential_stopping_summary[col] = sequential_stopping_summary[col].fillna(False).astype(bool)

sequential_stopping_summary["naive_time_saved_ratio"] = np.where(
    sequential_stopping_summary["naive_stopped"],
    (sequential_stopping_summary["final_time_since_start"] - sequential_stopping_summary["naive_first_stop_time"])
    / sequential_stopping_summary["final_time_since_start"],
    0.0,
)
sequential_stopping_summary["msprt_time_saved_ratio"] = np.where(
    sequential_stopping_summary["msprt_stopped"],
    (sequential_stopping_summary["final_time_since_start"] - sequential_stopping_summary["msprt_first_stop_time"])
    / sequential_stopping_summary["final_time_since_start"],
    0.0,
)
sequential_stopping_summary["sensitivity_included"] = ~sequential_stopping_summary["has_count_t_decrease"].fillna(False)
sequential_stopping_summary.to_csv(OUTPUT_DIR / "sequential_stopping_summary.csv", index=False)

display(
    sequential_stopping_summary.groupby("metric_id")
    .agg(
        series=("metric_id", "size"),
        msprt_stopped=("msprt_stopped", "sum"),
        naive_stopped=("naive_stopped", "sum"),
        median_msprt_saved=("msprt_time_saved_ratio", "median"),
    )
    .reset_index()
)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. PyMC hierarchical Bayesian model

每个 metric 单独建模，单位为 `experiment-variant-metric`。模型形式：

`observed_effect_i ~ Normal(delta_i, standard_error_i)`

`delta_i ~ Normal(mu_metric, tau_metric)`

只纳入 final checkpoint 中 `is_testable = true` 的记录。这里使用非中心化参数化，减少层级模型采样困难。"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def fit_metric_hierarchical_model(metric_id: int, group: pd.DataFrame, priors: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    prior = priors.loc[priors["metric_id"] == metric_id].iloc[0]
    y = group["absolute_effect"].astype(float).to_numpy()
    sigma = group["standard_error"].astype(float).to_numpy()
    pooled_sd = group["pooled_sd"].astype(float).to_numpy()
    n = len(group)

    observed_sd = max(float(np.std(y, ddof=1)), float(np.mean(sigma)), float(prior["tau_eb"]), 1e-8)
    mu_prior_sd = observed_sd * 5
    tau_prior_sd = max(float(prior["tau_eb"]) * 2, observed_sd, 1e-8)

    coords = {"series": np.arange(n)}
    with pm.Model(coords=coords) as model:
        mu_metric = pm.Normal("mu_metric", mu=float(prior["mu_eb"]), sigma=mu_prior_sd)
        tau_metric = pm.HalfNormal("tau_metric", sigma=tau_prior_sd)
        z = pm.Normal("z", mu=0, sigma=1, dims="series")
        delta = pm.Deterministic("delta", mu_metric + z * tau_metric, dims="series")
        pm.Normal("observed_effect", mu=delta, sigma=sigma, observed=y, dims="series")

        idata = pm.sample(
            draws=500,
            tune=500,
            chains=2,
            cores=1,
            target_accept=0.9,
            random_seed=RANDOM_SEED + metric_id,
            progressbar=False,
        )

    delta_samples = idata.posterior["delta"].stack(sample=("chain", "draw")).transpose("series", "sample").values
    posterior_mean = delta_samples.mean(axis=1)
    hdi_low = np.quantile(delta_samples, 0.025, axis=1)
    hdi_high = np.quantile(delta_samples, 0.975, axis=1)
    p_gt0 = (delta_samples > 0).mean(axis=1)
    p_lt0 = (delta_samples < 0).mean(axis=1)

    standardized_samples = delta_samples / pooled_sd[:, None]
    posterior_standardized_mean = standardized_samples.mean(axis=1)
    loss_ship = np.maximum(-standardized_samples, 0).mean(axis=1)
    loss_no_ship = np.maximum(standardized_samples, 0).mean(axis=1)
    best_terminal_loss = np.minimum(loss_ship, loss_no_ship)

    rhat_delta = az.rhat(idata, var_names=["delta"])["delta"].values
    ess_delta = az.ess(idata, var_names=["delta"], method="bulk")["delta"].values
    metric_max_rhat = float(np.nanmax(rhat_delta))
    metric_min_ess = float(np.nanmin(ess_delta))
    model_pass = bool(metric_max_rhat <= 1.05)

    result = group[KEY_COLS + [
        "time_since_start",
        "absolute_effect",
        "relative_lift",
        "standard_error",
        "pooled_sd",
        "cohens_d",
        "p_value",
        "reject_bh_global",
        "reject_bonferroni_global",
    ] + QUALITY_COLS].copy()
    result["posterior_effect_mean"] = posterior_mean
    result["posterior_effect_hdi_low"] = hdi_low
    result["posterior_effect_hdi_high"] = hdi_high
    result["posterior_p_effect_gt0"] = p_gt0
    result["posterior_p_effect_lt0"] = p_lt0
    result["posterior_standardized_mean"] = posterior_standardized_mean
    result["loss_ship"] = loss_ship
    result["loss_no_ship"] = loss_no_ship
    result["best_terminal_loss"] = best_terminal_loss
    result["evpi"] = best_terminal_loss
    result["rhat_delta"] = rhat_delta
    result["ess_bulk_delta"] = ess_delta
    result["metric_max_rhat"] = metric_max_rhat
    result["metric_min_ess"] = metric_min_ess
    result["bayesian_model_pass"] = model_pass
    result["mu_eb"] = float(prior["mu_eb"])
    result["tau_eb"] = float(prior["tau_eb"])

    diagnostics = {
        "metric_id": metric_id,
        "n_series": n,
        "metric_max_rhat": metric_max_rhat,
        "metric_min_ess": metric_min_ess,
        "bayesian_model_pass": model_pass,
    }
    return result, diagnostics


bayesian_rows = []
diagnostics_rows = []
for metric_id, group in testable_final.sort_values(KEY_COLS).groupby("metric_id"):
    print(f"开始采样 metric {metric_id}, n={len(group)}")
    result, diagnostics = fit_metric_hierarchical_model(int(metric_id), group.copy(), empirical_bayes_priors)
    bayesian_rows.append(result)
    diagnostics_rows.append(diagnostics)

bayesian_hierarchical_results = pd.concat(bayesian_rows, ignore_index=True)
bayesian_diagnostics = pd.DataFrame(diagnostics_rows)
bayesian_hierarchical_results.to_csv(OUTPUT_DIR / "bayesian_hierarchical_results.csv", index=False)

assert len(bayesian_hierarchical_results) == int(abtest["is_testable"].sum())
display(bayesian_diagnostics)
display(bayesian_hierarchical_results.head())"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 5. 决策框架：fixed-horizon、sequential、Bayesian 和 VOI

推荐动作默认阈值为 `VOI_THRESHOLD = 0.002` standardized-effect units。若 Bayesian 诊断未通过，则不进入正式推荐。不可检验 final row 保留在决策表中，但标记为 `not_testable`。"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """decision_base = abtest.copy()
decision_base = decision_base.merge(
    sequential_stopping_summary[
        KEY_COLS
        + [
            "testable_checkpoint_count",
            "naive_stopped",
            "naive_first_stop_time",
            "naive_time_saved_ratio",
            "msprt_stopped",
            "msprt_first_stop_time",
            "msprt_time_saved_ratio",
            "final_naive_p_value",
            "final_msprt_p_value",
            "sensitivity_included",
        ]
    ],
    on=KEY_COLS,
    how="left",
)
decision_base = decision_base.merge(
    bayesian_hierarchical_results[
        KEY_COLS
        + [
            "posterior_effect_mean",
            "posterior_effect_hdi_low",
            "posterior_effect_hdi_high",
            "posterior_p_effect_gt0",
            "posterior_p_effect_lt0",
            "posterior_standardized_mean",
            "loss_ship",
            "loss_no_ship",
            "best_terminal_loss",
            "evpi",
            "rhat_delta",
            "ess_bulk_delta",
            "metric_max_rhat",
            "metric_min_ess",
            "bayesian_model_pass",
        ]
    ],
    on=KEY_COLS,
    how="left",
)


def recommend(row: pd.Series, threshold: float) -> str:
    if not bool(row["is_testable"]):
        return "not_testable"
    if not bool(row.get("bayesian_model_pass", False)):
        return "diagnostic_hold"
    if row["posterior_p_effect_gt0"] >= 0.95 and row["loss_ship"] <= row["loss_no_ship"]:
        return "ship"
    if row["posterior_p_effect_lt0"] >= 0.95 and row["loss_no_ship"] < row["loss_ship"]:
        return "no_ship"
    if row["evpi"] > threshold:
        return "continue"
    return "inconclusive"


decision_recommendations = decision_base.copy()
decision_recommendations["voi_threshold"] = VOI_THRESHOLD
decision_recommendations["final_recommendation"] = decision_recommendations.apply(lambda row: recommend(row, VOI_THRESHOLD), axis=1)
decision_recommendations.to_csv(OUTPUT_DIR / "decision_recommendations.csv", index=False)

sensitivity_frames = []
for threshold in VOI_THRESHOLDS:
    temp = decision_base.copy()
    temp["voi_threshold"] = threshold
    temp["final_recommendation"] = temp.apply(lambda row: recommend(row, threshold), axis=1)
    sensitivity_frames.append(temp)
decision_sensitivity = pd.concat(sensitivity_frames, ignore_index=True)
decision_sensitivity.to_csv(OUTPUT_DIR / "decision_sensitivity.csv", index=False)

for required_col in QUALITY_COLS:
    assert required_col in decision_recommendations.columns
    assert required_col in decision_sensitivity.columns

display(decision_recommendations["final_recommendation"].value_counts().rename_axis("recommendation").reset_index(name="rows"))
display(
    decision_sensitivity.groupby(["voi_threshold", "final_recommendation"])
    .size()
    .reset_index(name="rows")
    .sort_values(["voi_threshold", "final_recommendation"])
)"""
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 6. 图表导出"))

    cells.append(
        nbf.v4.new_code_cell(
            """plt.figure(figsize=(8, 4))
sns.histplot(data=sequential_stopping_summary, x="msprt_time_saved_ratio", hue="metric_id", bins=30, element="step", common_norm=False)
plt.title("mSPRT time saved ratio by metric")
plt.xlabel("time_saved_ratio")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "msprt_time_saved_ratio_distribution.png", dpi=160)
plt.show()

plt.figure(figsize=(8, 4))
sns.histplot(data=bayesian_hierarchical_results, x="posterior_p_effect_gt0", hue="metric_id", bins=30, element="step", common_norm=False)
plt.title("Posterior P(effect > 0) distribution")
plt.xlabel("posterior_p_effect_gt0")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "posterior_probability_distribution.png", dpi=160)
plt.show()

plt.figure(figsize=(8, 4))
decision_counts = decision_recommendations.groupby(["metric_id", "final_recommendation"]).size().reset_index(name="rows")
sns.barplot(data=decision_counts, x="metric_id", y="rows", hue="final_recommendation")
plt.title("Decision recommendation by metric")
plt.xlabel("metric_id")
plt.ylabel("rows")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "decision_recommendation_by_metric.png", dpi=160)
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 7. 验证汇总

这里集中验证最终方案的核心约束：基础层行数、checkpoint 层可检验行数、Bayesian 行数、quality flag、诊断门槛和 SQL 校验口径。"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """validation = {
    "final_rows_equal_actual_series": len(final_checkpoints) == actual_series_count,
    "fixed_horizon_preserves_final_rows": len(abtest) == len(final_checkpoints),
    "fixed_horizon_testable_rows": int(abtest["is_testable"].sum()),
    "fixed_horizon_untestable_rows": int((~abtest["is_testable"]).sum()),
    "sequential_rows_equal_testable_checkpoints": len(sequential) == int(raw_ordered["is_checkpoint_testable"].sum()),
    "sequential_checkpoint_rows": len(sequential),
    "bayesian_rows_equal_testable_final": len(bayesian_hierarchical_results) == int(abtest["is_testable"].sum()),
    "bayesian_rows": len(bayesian_hierarchical_results),
    "decision_rows": len(decision_recommendations),
    "decision_quality_flags_present": all(col in decision_recommendations.columns for col in QUALITY_COLS),
    "all_metric_models_pass_rhat_105": bool(bayesian_hierarchical_results["bayesian_model_pass"].all()),
}
display(pd.Series(validation, name="value").to_frame())

assert validation["final_rows_equal_actual_series"]
assert validation["fixed_horizon_preserves_final_rows"]
assert validation["sequential_rows_equal_testable_checkpoints"]
assert validation["bayesian_rows_equal_testable_final"]
assert validation["decision_quality_flags_present"]"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 8. 结论入口

第二阶段输出把三层方案串起来：基础层给出 fixed-horizon 统计结论；进阶层给出 checkpoint 级 sequential 监控和层级后验；应用层把显著性、后验概率、expected loss 和 VOI 合并成可解释的实验决策表。"""
        )
    )

    nb["cells"] = cells
    Path("notebooks").mkdir(exist_ok=True)
    nbf.write(nb, "notebooks/asos_sequential_bayesian_decision_zh.ipynb")


if __name__ == "__main__":
    main()
