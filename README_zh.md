# scorecardpy 中文使用说明

本仓库是原始项目 [`ShichenXie/scorecardpy`](https://github.com/ShichenXie/scorecardpy) 的适配版，原作者为 Shichen Xie。原项目使用 MIT License，本仓库已保留原始版权声明和许可证文本，详见 `LICENSE`。

本仓库不是官方上游项目。为了兼容已有代码，Python 包导入名仍保持为 `scorecardpy`。

上游 credit、数据集出处和版权检查记录见 `NOTICE.md` 与 `COPYRIGHT_REVIEW.md`。

`scorecardpy` 是一个用于信用评分卡建模的 Python 工具包，覆盖常见评分卡流程：数据准备、训练/测试集切分、IV 变量筛选、WOE 分箱、WOE 转换、逻辑回归、评分卡生成、评分计算、模型评估、PSI 监控和分箱可视化。

当前版本已针对较新的 Python 数据分析环境做过兼容处理，包括 Python 3.13、pandas 3、NumPy 2、scikit-learn 1.8。

## 运行环境

在已安装依赖的 Python 环境中运行即可。建议使用 Python 3.13 或较新的 Python 3 版本，并提前安装 `numpy`、`pandas`、`scikit-learn`、`statsmodels`、`matplotlib` 等常用数据分析依赖。

## 安装

从源码目录安装：

```powershell
python -m pip install --force-reinstall "C:\Coding project\scorecardpy"
```

从 zip 包安装：

```powershell
python -m pip install --force-reinstall "C:\Coding project\scorecardpy-0.1.9.8.zip"
```

如果依赖已经装好，可以用 `--no-deps` 避免 pip 重新解析依赖：

```powershell
python -m pip install --no-deps --force-reinstall "C:\Coding project\scorecardpy-0.1.9.8.zip"
```

验证安装：

```python
import scorecardpy as sc

print(sc.__version__)
print(sc.germancredit().shape)
```

## 主要函数

| 函数 | 用途 |
| --- | --- |
| `germancredit()` | 加载内置 German Credit 示例数据 |
| `split_df()` | 切分 train/test 或 train/validation/test |
| `iv()` | 计算信息值 IV |
| `var_filter()` | 按 IV、缺失率、单一值占比等规则筛选变量 |
| `woebin()` | 创建 WOE 分箱 |
| `woebin_plot()` | 绘制分箱样本分布和坏账率图 |
| `woebin_ply()` | 用分箱结果把原始变量转换成 WOE 变量 |
| `woebin_adj()` | 交互式调整分箱断点 |
| `scorecard()` | 根据分箱和已训练模型生成评分卡 |
| `scorecard2()` | 在函数内部训练逻辑回归并生成评分卡 |
| `scorecard_ply()` | 应用评分卡，计算样本分数 |
| `perf_eva()` | 计算 KS、AUC、Gini、Lift、ROC、PR 等指标和图 |
| `perf_psi()` | 计算不同样本集之间的 PSI |
| `one_hot()` | 独热编码分类变量 |
| `vif()` | 计算方差膨胀因子 VIF |

## 目标变量规则

目标变量必须是二分类。默认 `positive="bad|1"`，也就是说：

- 值为 `bad` 或 `1` 的样本会被识别为坏样本，并转换为 `1`
- 另一个类别会转换为 `0`

以内置 German Credit 数据为例：

```python
dat = sc.germancredit()
print(dat["creditability"].value_counts())
```

其中 `bad` 会被转换为 `1`，`good` 会被转换为 `0`。

如果你的坏样本标签不是 `bad`，可以在支持 `positive` 参数的函数中指定：

```python
iv_table = sc.iv(df, y="target", positive="default|1|bad")
```

## 完整建模流程示例

下面示例覆盖从 import 到评分卡和 PSI 的完整流程。脚本会把图和表保存到 `scorecardpy_demo_output` 目录。

```python
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import scorecardpy as sc
from sklearn.linear_model import LogisticRegression


output_dir = Path("scorecardpy_demo_output")
output_dir.mkdir(exist_ok=True)


def save_current_fig(name):
    plt.tight_layout()
    plt.savefig(output_dir / name, dpi=160)
    plt.close()


# 1. 加载数据
dat = sc.germancredit()
print("raw data:", dat.shape)


# 2. 切分 train/test。传入 y 后会按目标变量分层抽样
dt_list = sc.split_df(dat, y="creditability", ratio=[0.7, 0.3], seed=2026)
train = dt_list["train"]
test = dt_list["test"]

print("train:", train.shape)
print("test:", test.shape)


# 3. 只在训练集上做变量筛选，避免测试集信息泄露
train_sel = sc.var_filter(train, y="creditability")
x_cols = [c for c in train_sel.columns if c != "creditability"]
test_sel = test[["creditability"] + x_cols]


# 4. 只在训练集上做 WOE 分箱
bins = sc.woebin(train_sel, y="creditability", print_step=0)
print("number of binned variables:", len(bins))


# 5. 保存前 5 个变量的分箱图
bin_figs = sc.woebin_plot(bins)
for i, (var, fig) in enumerate(bin_figs.items()):
    if i >= 5:
        plt.close(fig)
        continue
    fig.suptitle(f"WOE binning: {var}")
    fig.tight_layout()
    fig.savefig(output_dir / f"woe_binning_{i + 1}_{var}.png", dpi=160)
    plt.close(fig)


# 6. WOE 转换
train_woe = sc.woebin_ply(train_sel, bins, print_step=0)
test_woe = sc.woebin_ply(test_sel, bins, print_step=0)

y_train = train_woe["creditability"]
X_train = train_woe.loc[:, train_woe.columns != "creditability"]

y_test = test_woe["creditability"]
X_test = test_woe.loc[:, test_woe.columns != "creditability"]


# 7. 训练逻辑回归
# scikit-learn 1.8 以后 penalty 参数会产生弃用警告，因此使用 l1_ratio=1
model = LogisticRegression(
    C=0.9,
    solver="saga",
    l1_ratio=1,
    max_iter=3000,
    random_state=2026,
)
model.fit(X_train, y_train)


# 8. 模型评估
pred_train = model.predict_proba(X_train)[:, 1]
pred_test = model.predict_proba(X_test)[:, 1]

perf_train = sc.perf_eva(
    y_train,
    pred_train,
    title="Train",
    plot_type=["ks", "roc", "lift", "pr"],
    show_plot=False,
)

perf_test = sc.perf_eva(
    y_test,
    pred_test,
    title="Test",
    plot_type=["ks", "roc", "lift", "pr"],
    show_plot=False,
)

print("train KS:", perf_train["KS"])
print("train AUC:", perf_train["AUC"])
print("train Gini:", perf_train["Gini"])
print("test KS:", perf_test["KS"])
print("test AUC:", perf_test["AUC"])
print("test Gini:", perf_test["Gini"])


# 9. 生成评分卡
card = sc.scorecard(
    bins,
    model,
    X_train.columns,
    points0=600,
    odds0=1 / 19,
    pdo=50,
)

print("scorecard sections:", list(card.keys()))
print(card["basepoints"])


# 10. 应用评分卡
score_train = sc.scorecard_ply(train_sel, card, print_step=0)
score_test = sc.scorecard_ply(test_sel, card, print_step=0)

print(score_train.head())
print(score_test.head())


# 11. 分数分布图：train vs test
plt.figure(figsize=(10, 5))
plt.hist(score_train["score"], bins=30, alpha=0.6, label="Train")
plt.hist(score_test["score"], bins=30, alpha=0.6, label="Test")
plt.xlabel("Score")
plt.ylabel("Count")
plt.title("Score Distribution")
plt.legend()
save_current_fig("score_distribution_train_test.png")


# 12. 训练集分数分布：好坏样本对比
train_score_with_y = pd.DataFrame(
    {
        "creditability": y_train.reset_index(drop=True),
        "score": score_train["score"].reset_index(drop=True),
    }
)

plt.figure(figsize=(10, 5))
plt.hist(
    train_score_with_y.loc[train_score_with_y["creditability"] == 0, "score"],
    bins=30,
    alpha=0.6,
    label="Good",
)
plt.hist(
    train_score_with_y.loc[train_score_with_y["creditability"] == 1, "score"],
    bins=30,
    alpha=0.6,
    label="Bad",
)
plt.xlabel("Score")
plt.ylabel("Count")
plt.title("Train Score Distribution by Creditability")
plt.legend()
save_current_fig("score_distribution_by_creditability.png")


# 13. PSI
psi_result = sc.perf_psi(
    score={
        "train": score_train,
        "test": score_test,
    },
    label={
        "train": y_train.reset_index(drop=True),
        "test": y_test.reset_index(drop=True),
    },
    return_distr_dat=True,
    show_plot=False,
)

print(psi_result["psi"])
print("plots saved to:", output_dir)
```

运行：

```powershell
python demo.py
```

## 缺失值和特殊值处理

缺失值默认会被当成单独的特殊分箱。

如果某个变量中存在 `NaN`，`woebin()` 会自动把 `"missing"` 加入这个变量的特殊值列表，除非你已经在 `breaks_list` 或 `special_values` 中手动指定了缺失值处理方式。

最终分箱表中会出现：

```text
bin = "missing"
```

这一行和普通分箱一样，会计算：

- `count`
- `count_distr`
- `good`
- `bad`
- `badprob`
- `woe`
- `bin_iv`
- `total_iv`

`woebin_plot()` 不会丢弃缺失值分箱，会把 `"missing"` 当成 x 轴上的一个普通分箱画出来。

手动指定特殊值：

```python
special_values = {
    "age_in_years": ["missing"],
    "purpose": ["missing", "others"],
}

bins = sc.woebin(
    train,
    y="creditability",
    special_values=special_values,
)
```

把缺失值和某个类别合并：

```python
breaks_list = {
    "purpose": ["car (new)", "radio/television", "others%,%missing"]
}

bins = sc.woebin(
    train,
    y="creditability",
    breaks_list=breaks_list,
)
```

## 手动分箱

数值变量：

```python
breaks_list = {
    "age_in_years": [26, 35, 45, 60],
    "credit_amount": [1000, 3000, 5000, 8000],
}

bins = sc.woebin(train, y="creditability", breaks_list=breaks_list)
```

类别变量：

```python
breaks_list = {
    "housing": ["rent", "own", "for free"],
    "purpose": [
        "car (new)%,%car (used)",
        "radio/television",
        "education%,%business%,%others",
    ],
}

bins = sc.woebin(train, y="creditability", breaks_list=breaks_list)
```

## WOE 转换

创建分箱后，用同一套分箱把原始变量转换成 WOE：

```python
train_woe = sc.woebin_ply(train, bins)
```

输出会保留目标列，并把入模变量转换为 `_woe` 后缀的 WOE 变量。

对没有目标列的新样本也可以转换：

```python
new_woe = sc.woebin_ply(new_data, bins)
```

## 评分卡参数

`scorecard()` 使用三个常见评分卡刻度参数：

- `points0`：基准 odds 下的分数
- `odds0`：基准 odds
- `pdo`：odds 翻倍时分数变化量

示例：

```python
card = sc.scorecard(
    bins,
    model,
    X_train.columns,
    points0=600,
    odds0=1 / 19,
    pdo=50,
)
```

应用评分卡：

```python
scores = sc.scorecard_ply(raw_data, card)
```

默认只输出总分：

```text
score
642
367
636
```

如果要保留各变量贡献分：

```python
scores_detail = sc.scorecard_ply(raw_data, card, only_total_score=False)
```

## 模型评估

预测概率评估：

```python
perf = sc.perf_eva(
    label=y_test,
    pred=pred_test,
    title="Test",
    plot_type=["ks", "roc", "lift", "pr"],
    show_plot=True,
)

print(perf["KS"])
print(perf["AUC"])
print(perf["Gini"])
```

PSI：

```python
psi = sc.perf_psi(
    score={
        "train": score_train,
        "test": score_test,
    },
    label={
        "train": y_train.reset_index(drop=True),
        "test": y_test.reset_index(drop=True),
    },
    return_distr_dat=True,
)

print(psi["psi"])
```

## 绘图说明

在 Spyder 或 notebook 中可以直接显示图：

```python
import matplotlib.pyplot as plt

figs = sc.woebin_plot(bins)
plt.show()
```

脚本中建议保存图：

```python
figs = sc.woebin_plot(bins)
for var, fig in figs.items():
    fig.savefig(f"woe_{var}.png", dpi=160)
    plt.close(fig)
```

## 推荐建模流程

生产风格流程建议如下：

1. 先切分 train/test/OOT。
2. 只在 train 上运行 `var_filter()`。
3. 只在 train 上创建 WOE 分箱。
4. 用同一套 bins 转换 validation/test/OOT/new data。
5. 在 train WOE 数据上训练模型。
6. 在 validation/test/OOT 上评估模型。
7. 根据 train bins 和训练好的模型生成评分卡。
8. 用 PSI 监控分数分布漂移。

不要在全量数据上先分箱再切分，否则测试集信息会泄露到训练过程。

## 常见问题

### `split_df()` 后目标列丢失

请使用当前修复后的版本。pandas 3 下已修复分层抽样后目标列被丢弃的问题。

### `woebin_plot()` 报 `KeyError: 'variable'`

请使用当前修复后的版本。pandas 3 下已修复 grouped 计算后 `variable` 列丢失的问题。

### scikit-learn 1.8 的 `penalty` 警告

使用：

```python
model = LogisticRegression(
    solver="saga",
    l1_ratio=1,
    C=0.9,
    max_iter=3000,
)
```

## 构建包

构建 wheel 和源码包：

```powershell
python -m build --sdist --wheel
```

创建源码 zip：

```powershell
Set-Location 'C:\Coding project\scorecardpy'
Compress-Archive -Path '*.py','pyproject.toml','MANIFEST.in','README.md','README_zh.md','data' -DestinationPath 'C:\Coding project\scorecardpy-0.1.9.8.zip' -Force
```
