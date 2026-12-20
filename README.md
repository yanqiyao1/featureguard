# FeatureGuard

FeatureGuard 静态检查同一个 scikit-learn 模型在训练和预测时使用的特征顺序。它从 Python 源码追踪每一列的名称，遇到错位时指出第一个不同的位置。**检查过程只用 Python 标准库，不执行待检查的程序。**

[课程项目报告（PDF）](docs/report.pdf) · [报告与源码链接](docs/report.md) · [实验记录](docs/case-study.md)

## 一笔报价为什么从 320 元变成了 680 元？

人工每小时 80 元，设备每小时 20 元。一笔订单需要人工 2 小时、设备 8 小时。训练时第一列是人工工时，报价时却把设备工时放在了前面。

```python
# training.py
training_matrix = pack(history, ["labor_hours", "machine_hours"])

# quote.py
features = pack(request, ["machine_hours", "labor_hours"])
quote = model.predict(features)
```

两处调用的是同一个 [`pack`](examples/reordered/features.py)，区别在于传入的列名顺序。它按列表取列，再用 `.to_numpy()` 转为数组。此时列名已经丢失，模型收到的仍是两列数值，算出的是 `8 × 80 + 2 × 20 = 680` 元。

在仓库根目录用 **Python 3.10 或更高版本** 运行下面的命令。

```sh
python3 -m featureguard examples/reordered/quote.py
```

输出中可以直接看到第一处差异。两次选列都指向 `features.py` 第 5 行，沿着 `call` 往回看，就能找到传入不同列表的 [training.py 第 12 行](examples/reordered/training.py#L12) 和 [quote.py 第 11 行](examples/reordered/quote.py#L11)。

```text
quote.py:12:9: FG001 Prediction uses the fitted feature names in a different order. First difference at position 1: expected 'labor_hours', got 'machine_hours'.
  expected: ["labor_hours", "machine_hours"]
  actual: ["machine_hours", "labor_hours"]
  call: quote.py:9:9
  call: training.py:12:23
  call: quote.py:11:12
  fit: training.py:14:5
  fit features: features.py:5:12
  prediction features: features.py:5:12
1 prediction site, 0 verified, 1 diagnostic
```

预期退出码为 `1`。修复时可以让训练和预测共用一份有序配置，见[共享配置示例](examples/shared/quote.py)。如果还需要按别的顺序展示列，先复制列表，避免改动预测使用的配置。

## 再看两个容易误判的例子

```sh
python3 -m featureguard examples/reordered/callback.py
python3 -m featureguard examples/shared/quote.py
python3 -m featureguard examples/shared/quote.py --max-paths 1
```

| 检查对象 | 已验证 / 识别到的预测点 | 预期结果 |
| --- | ---: | --- |
| [先取列，再调用保存的反转方法](examples/reordered/callback.py) | 2 / 3 | 第 19 行报 `FG001`，第 15 行的 `reorder()` 改变了列表。此前取出的矩阵和后来按下标换回的矩阵都能通过 |
| 共享配置，默认保留 32 条路径 | 1 / 1 | 两条分支选择的列序不同，每条分支内训练与预测一致 |
| 同一文件，路径预算降为 1 | 0 / 1 | `FG900` 提示发生合并，`FG003` 表示列序已无法确定 |

## 检查自己的代码

选择能调用到训练和预测的入口文件。以下命令可直接在示例上运行，替换入口和项目根目录即可检查其他项目。

```sh
python3 -m featureguard examples/shared/quote.py --root examples/shared --format json --require-prediction
```

- `--root` 指定本地模块的搜索根目录，默认为入口所在目录。行、列从 1 开始，文件位置相对于根目录。
- `--require-prediction` 适合持续集成。通过 `joblib.load` 读取的模型通常无法追溯到训练点，可能得到零个预测点。此选项会将零覆盖报告为 `FG901`。
- JSON 输出的 `schema_version` 为 1。`stats.predictions` 统计预测调用的源码位置数。一个位置即使被多次调用也只计一次，所有已建模的到达状态都匹配才计入 `stats.verified`。诊断和输入错误分别放在 `diagnostics` 和 `errors`。

| 规则 | 如何解读 |
| --- | --- |
| `FG001` | 所有已建模路径上，列名及出现次数相同，顺序不同 |
| `FG002` | 所有已建模路径都不匹配，至少一条路径存在缺列、多列、改名或重复次数变化 |
| `FG003` | 没有发现明确错位，但缺少训练记录或列序等依据 |
| `FG004` | 部分路径有错位，其他路径匹配或无法判断 |
| `FG900` | 遇到未支持的操作或超过分析预算，具体原因见对应位置 |
| `FG901` | 启用 `--require-prediction` 后没有识别到预测点 |

退出码 `0` 表示无诊断，`1` 表示有诊断，`2` 表示命令参数或输入文件有误。若要安装为命令行工具，在虚拟环境中执行 `python3 -m pip install .`，之后可用 `featureguard` 代替 `python3 -m featureguard`。

## 分析范围

- [列序转移规则](featureguard/domain.py) 支持显式字符串列表、`df.loc[:, cols]`、`.values`、`.to_numpy()`、`np.asarray(x)`、`np.hstack` 和 `np.concatenate(..., axis=1)`。已知列序后，可以追踪数组的 `x[:, [1, 0]]`、`x[:, ::-1]` 和 DataFrame 的 `.iloc[:, ...]`。位置选择要求行轴为 `:`，列轴为整数字面量列表或静态切片。
- [分析引擎](featureguard/engine.py) 从入口沿本地普通函数传播参数和返回值。[路径状态](featureguard/state.py) 分别记录模型最近一次训练和列名列表的当前内容。对已知的列名列表，`cols = a + b` 新建列表，`cols += b` 原地扩展并影响别名。还可追踪绑定方法、`copy`、`reverse`、无参数 `sort` 及参数已知的 `append` 和 `extend`。
- [诊断汇总](featureguard/diagnostics.py) 检查已识别估计器的 `predict`、`predict_proba` 和 `decision_function`。动态生成的列名、跨进程模型、复杂 Pipeline、循环和隐藏的副作用可能使分析失去依据或漏报。同名特征的单位和计算方式也不在检查范围内。

## 复现实验

```sh
python3 -W error -m unittest discover -s tests -v
python3 -m tools.experiment
python3 -m tools.compare
```

前两条只需标准库。测试套件已包含 63 个生成程序的检查。最后一条需要本地 Git 历史中包含 `19bc49b`，它用同一套用例比较两个版本，不切换当前工作区。符合预期的案例从 45 个增至 63 个，旧版误判为通过的 3 个错序程序均已检出。

[实验记录](docs/case-study.md) 给出了三次报价、NumPy 和 pandas 下标对照、留出集误差的复现步骤。

报告正文见 [docs/report.md](docs/report.md)。如需重新生成 PDF，在仓库根目录运行 [`tools/render-report.sh`](tools/render-report.sh)。排版需要 Pandoc 3.8 以上、XeLaTeX（含 xeCJK）、Fontconfig 和简体中文字体。可设置 `CJK_FONT` 指定字体名称。
