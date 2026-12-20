<h1 align="center">
  <img src="docs/assets/featureguard.svg" width="100%" alt="FeatureGuard · 训练与推理特征顺序检查器">
</h1>

<p align="center">
  <a href="docs/report.pdf"><strong>报告 PDF</strong></a> ·
  <a href="docs/report.md">在线阅读</a> ·
  <a href="docs/case-study.md">实验记录</a> ·
  <a href="examples/reordered/callback.py">示例</a>
</p>

**FeatureGuard** 从 Python 源码检查 scikit-learn 模型在训练和预测时的特征顺序。即使 `.to_numpy()` 去掉了列名，它也能追踪各列的来源，指出与模型上次训练相比，第几列最先发生了错位。

## 同一笔订单，三次报价

在仓库根目录运行以下命令。静态检查只需 **Python 3.10 或更高版本** 的标准库，不执行被检查的代码。

```sh
python3 -m featureguard \
 examples/reordered/callback.py
```

[训练时](examples/reordered/training.py#L12-L14)，第一列是人工工时，每小时 80 元。第二列是设备工时，每小时 20 元。一笔订单用了 2 小时人工、8 小时设备，应该报 **320 元**。[实际运行示例](docs/case-study.md#2-复现报告里的三次报价)时，三次输入的形状都是 `(1, 2)`。

<p align="center">
  <img src="docs/assets/quotes.svg" width="720" alt="第 18 行按人工、设备的顺序报价 320 元。第 19 行两列互换，报价 680 元，报 FG001。第 20 行换回原顺序，报价恢复到 320 元。">
</p>

**第 19 行报 `FG001`，其余两处通过。** [第 15 行](examples/reordered/callback.py#L14-L16)的 `reorder()` 反转了列名列表。已经取出的矩阵不受影响，随后取出的矩阵却把设备工时放在了第一列。于是[第二次预测](examples/reordered/callback.py#L18-L20)算出 `8 × 80 + 2 × 20 = 680` 元。最后一次调用通过 `[:, [1, 0]]` 换回原顺序。

<details>
<summary><strong>查看完整诊断</strong> · 3 个预测点，2 个通过，退出码为 1</summary>

```text
callback.py:19:7: FG001 Prediction uses the fitted feature names in a different order. First difference at position 1: expected 'labor_hours', got 'machine_hours'.
  expected: ["labor_hours", "machine_hours"]
  actual: ["machine_hours", "labor_hours"]
  call: callback.py:9:9
  call: training.py:12:23
  call: callback.py:12:10
  list.reverse: callback.py:15:1
  call: callback.py:16:9
  fit: training.py:14:5
  fit features: features.py:5:12
  prediction features: features.py:5:12
3 prediction sites, 2 verified, 1 diagnostic
```

训练和预测都经过 [`features.py` 第 5 行](examples/reordered/features.py#L5)。`fit` 指向训练位置，`call` 指向各次函数调用，`list.reverse` 标出改变列序的那一步。

</details>

<details>
<summary><strong>另一个例子</strong> · 训练和预测用了同一个取列函数，为什么还会错？</summary>

两处调用的 [`pack`](examples/reordered/features.py) 都按实参取列再调用 `.to_numpy()`。对照 [training.py](examples/reordered/training.py#L12) 和 [quote.py](examples/reordered/quote.py#L11-L12) 就能看到区别。

```python
# training.py
training_matrix = pack(history, ["labor_hours", "machine_hours"])

# quote.py
features = pack(request, ["machine_hours", "labor_hours"])
quote = model.predict(features)
```

```sh
python3 -m featureguard \
  examples/reordered/quote.py
```

预期在 `quote.py:12:9` 报 `FG001`。修复时可以让训练和预测[共用一份有序配置](examples/shared/quote.py)。如果要倒序展示列名，先复制一份列表。

</details>

## 检查自己的代码

选择一个能调用到训练和预测的入口文件。以下命令用[共享配置示例](examples/shared/quote.py)演示，预期有一个预测点通过验证，退出码为 `0`。

```sh
python3 -m featureguard \
  examples/shared/quote.py \
  --root examples/shared \
  --format json \
  --require-prediction
```

- `--root` 指定本地模块的搜索根目录，默认为入口所在目录。诊断路径相对于根目录，行列号从 1 开始。
- `--format json` 便于脚本读取。先看 `stats.predictions` 识别到多少个预测位置，再看 `stats.verified` 有多少个通过。
- `--require-prediction` 适合持续集成。若模型由 `joblib.load` 等方式加载，分析器可能识别不到预测点。启用此项后，零覆盖会触发 `FG901`。

在虚拟环境中运行 `python3 -m pip install .` 后，也可以直接使用 `featureguard` 命令。退出码 `0` 表示无诊断，`1` 表示有诊断，`2` 表示命令参数或输入文件有误。

<details>
<summary><strong>诊断编号和 JSON 字段</strong></summary>

| 编号 | 含义 |
| --- | --- |
| `FG001` | 各条路径的列名及出现次数均与训练时相同，顺序不同 |
| `FG002` | 各条路径都不匹配，至少一条有缺列、多列、改名或重复次数变化 |
| `FG003` | 没有发现明确错位，但缺少训练记录或列序等依据 |
| `FG004` | 部分路径错位，其他路径匹配或无法判断 |
| `FG900` | 遇到未支持的操作或超过分析预算，具体原因见对应位置 |
| `FG901` | 启用 `--require-prediction` 后没有识别到预测点 |

这里的路径指分析器已建模并到达该位置的路径。同一预测位置即使被调用多次也只计一次，所有到达状态都匹配才计入 `verified`。

JSON 的 `schema_version` 为 1。`diagnostics` 存放诊断，`errors` 存放输入错误。`expected` 和 `actual` 分别给出训练和预测的列名序列，`related` 列出关联源码位置。

</details>

## 分析器怎样判断列序

| 课程方法 | 在报价程序中解决的问题 |
| --- | --- |
| [前向数据流](featureguard/domain.py) | 把有序列名、重复次数和来源位置保存在抽象值中，传给后续操作。 |
| [过程间分析](featureguard/engine.py) | 对三次 `pack` 调用分别绑定实参。按调用展开本地函数，按手写摘要处理库调用。 |
| [别名分析](featureguard/state.py) | `reorder` 绑定到原列表，已取出的矩阵保留当时的列序。模型别名共享同一份训练记录。 |
| [路径敏感分析](featureguard/engine.py#L244) | 分支各自保留训练和预测的列序。[诊断模块](featureguard/diagnostics.py)汇总到达同一预测位置的结果。 |

**路径预算会改变判断吗？** [共享配置示例](examples/shared/quote.py#L9-L18)有两种可能的列序，但每条分支内训练和预测始终一致。默认预算为 32，工具能验证该预测。把预算降到 1，两个分支提前汇合，工具会报 `FG900` 和 `FG003`，表示已无法确认列序。

```sh
python3 -m featureguard \
  examples/shared/quote.py \
  --max-paths 1
```

<details>
<summary><strong>支持哪些选列、拼接和模型调用？</strong></summary>

- **按名称选列** 支持显式字符串列表、`df[cols]`、`df.loc[:, cols]`、`.values`、`.to_numpy()` 和 `np.asarray(x)`。
- **按位置选列** 已知原列序时支持数组的 `x[:, [1, 0]]`、`x[:, ::-1]` 和 DataFrame 的 `.iloc[:, ...]`。行轴须为 `:`，列轴为整数字面量列表或静态切片。
- **拼接和修改** 支持 `np.hstack` 和 `np.concatenate(..., axis=1)`。对已知列名列表，`cols = a + b` 新建列表，`cols += b` 原地扩展并影响别名。还会追踪 `copy`、`reverse`、无参数 `sort` 及参数已知的 `append` 和 `extend`。
- **模型调用** 对[可识别的估计器](featureguard/domain.py)检查 `fit` 之后的 `predict`、`predict_proba` 和 `decision_function`。

</details>

动态生成的列名、跨进程模型、复杂 Pipeline、循环和未跟踪的副作用可能导致分析失去依据或漏报。同名特征的单位和计算方式也不在检查范围内。

## 复现实验

[![测试状态](https://github.com/yanqiyao1/featureguard/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/yanqiyao1/featureguard/actions/workflows/test.yml)　Python 3.10 · 3.12 · 3.14

```sh
python3 -W error -m unittest \
  discover -s tests -v
python3 -m tools.experiment
python3 -m tools.compare
```

前两条只需标准库。测试套件已包含 63 个生成程序的检查。最后一条用同一批程序比较两个版本，需要本地 Git 历史中包含 `19bc49b`，不会切换当前工作区。

| 对照项目 | 旧版 `19bc49b` | 当前版本 |
| --- | ---: | ---: |
| 结果符合预期的程序 | 45 / 63 | **63 / 63** |
| 错序却被判为通过的程序 | 3 | **0** |

这些受控程序不能用来估计实际项目的检出率。[实验记录](docs/case-study.md)还给出了 878 次 NumPy 和 pandas 下标操作的独立对照，以及在 111 行留出数据上交换两列后的预测误差。

<details>
<summary>从 Markdown 重新生成课程报告</summary>

在仓库根目录运行 [`tools/render-report.sh`](tools/render-report.sh)，它会把 [docs/report.md](docs/report.md) 排版成 PDF。需要 Pandoc 3.8 以上、XeLaTeX（含 xeCJK）、Fontconfig 和简体中文字体。可设置 `CJK_FONT` 指定字体名称。

</details>
