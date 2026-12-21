# RAHMT-4-1：基础模型（只有两个宽度超参数）

本目录只包含**一个固定配置的基础模型**：没有消融开关、没有变体表、没有维度扫描代码。

- 消融实验见 `../RAHMT-4-1-消融/`
- 维度扫描存档见 `../RAHMT-4-1-维度分析/`

## 1. 超参数与配置一览

**模型只有两个宽度超参数**：`factor_dim`（F）与 `dec_dim`；其余宽度全部由它们派生。

| 项 | 取值 | 落点 |
|---|---|---|
| 因子维度 **`factor_dim`** | **100** | `utils.py` 的 `--factor_dim`；生物分支输出、超图分支输出、融合宽度、解码器输入 `3F+2`、单药头输入 `2F` 全部由它派生 |
| 解码器宽度 **`dec_dim`** | **512** | `utils.py` 的 `--dec_dim`；第一层 = `dec_dim`，**第二层固定为 `dec_dim // 2` = 256** |
| 单药头输入 | **2F**（`feat_dim=2`，写死） | `RAHMT.py` 的 `SingleDrugHead` |
| 解码器 | **对称**（`SymmetricPairDecoder`，交换 A/B 结果不变） | `RAHMT.py` |
| 生物分支 / 超图分支 / 单药任务 / 单药条件输入 | **全部开启** | `RAHMT.py` |
| 融合方式 | `(1-s)·hyper + s·bio`，`s = --bio_residual_scale = 0.5` | `RAHMT.forward` |
| 超图卷积层数 `nlayer` | 2 | `utils.py` 默认 |
| 单药损失权重 `alpha` | 0.5（`alpha` 只乘单药项） | `utils.py` 的 `--alpha` |
| 优化器 | Adam，`lr=1e-3`，`weight_decay=1e-4` | `utils.py` 默认 |
| 训练轮数 | `maxiters=2000` | `utils.py` 默认 |
| 模型选择 / 早停 | **验证集 Pearson r**，`patience=300` | `utils.py` + `Model_Train_Set.py` |
| 随机种子 | 0 | `Main_CV.py` |

**总参数 = 623,098**（`n_drug=283`、`n_cell=152`、`dim_drug=75`、`dim_cline=1000`）。
比合并前（598,222）多 24,876，来源是超图节点嵌入与第一层卷积的输入宽度由 64 提升到 `factor_dim=100`。

## 2. 结构

```
分支 A（生物特征）  分子图 GCN（75 -> 128 -> 100）+ 细胞系 MLP（1000 -> 128 -> 100）──┐
                                                                                    ├─ 固定权重融合
分支 B（超图结构）  可学习节点嵌入(64) + HypergraphConv(2 层) -> 100 ────────────────┘
                                                                                    │
                                    ┌───────────────────────────────────────────────┘
                                    ↓
            对称解码器 [A+B, |A-B|, cell, ŝ_A±ŝ_B] -> 302 -> 512 -> 256 -> 1   → 协同分数
                                    ↓
                      单药敏感性头 [药物因子, 细胞系因子] -> 200 -> 128 -> 64 -> 1  → RI（辅助）

loss = SmoothL1(协同预测, 标签) + alpha · SmoothL1(单药 RI)
```

- 超图 = 「药物-药物-细胞系」三元超边，**只用训练折里协同标签 ≥ 10 的样本**构造
- 单药条件 `ŝ` 用的是**预测值**，因此不构成标签泄漏（CV_cell 里测试细胞系的单药标签本来就是屏蔽的）

## 3. 三套交叉验证（全跑）

| CV | 留出的是什么 | 说明 |
|---|---|---|
| `CV_cell` | 细胞系 | 测试细胞系的全部协同样本不可见，考察对新细胞系的泛化 |
| `CV_triplet_1` | 药物对-细胞组 | 对称三元组划分 |
| `CV_drug_combination` | 药物组合 | 考察对新药物组合的泛化；单药掩码在各版本里一致，是横向对比最干净的一列 |

每套 5 折，数据集 `['ONEIL', 'ALMANAC']`。

## 4. 运行

```powershell
cd My_model\RAHMT-4-1
$env:PYTHONIOENCODING="utf-8"; $env:PYTHONUTF8="1"
& D:\python_env\torch2\python.exe Main_CV.py        # 3 CV x 5 折 x 2 数据集
& D:\python_env\torch2\python.exe Get_result.py     # 生成 All_result.xlsx
```

落盘：`Result/RAHMT/result_<CV>/<数据集>.txt`（每个文件是 5 折均值一行）。

只跑一个数据集：把 `Main_CV.py` 里的 `data_set_names` 改成 `['ONEIL']`。

## 5. 可调超参数（全部在 `utils.py` 的 `parse()` 里，可直接命令行覆盖）

| 参数 | 默认 | 含义 |
|---|---|---|
| `--factor_dim` | 100 | 因子维度 F（两分支输出、融合宽度、解码器输入 `3F+2`、单药头输入 `2F`） |
| `--dec_dim` | 512 | 解码器第一层宽度，第二层固定为 `dec_dim // 2` |
| `--alpha` | 0.5 | 单药辅助损失权重 |
| `--bio_residual_scale` | 0.5 | 融合权重 `s`：`(1-s)·hyper + s·bio` |
| `--single_drug_loss_beta` | 0.5 | 单药辅助任务 SmoothL1 的 `beta` |
| `--nlayer` | 2 | 超图卷积层数 |
| `--lr` / `--L2` | 1e-3 / 1e-4 | 学习率 / weight decay |
| `--maxiters` / `--patience` | 2000 / 300 | 训练轮数 / 验证集 r 早停耐心 |
| `--chunk` | 524288 | 分块大小（只影响显存与速度，不影响结果） |

宽度参数**只有一个来源**：`parse()`。`Main_CV.py` 与 `Model_Train_Set.py` 都不再重复设定，避免"三处不一致"。

## 6. 文件职责

| 文件 | 职责 |
|---|---|
| `RAHMT.py` | 模型：`BioEncoder` / `HyperEncoder` / `SymmetricPairDecoder` / `SingleDrugHead` / `RAHMT`（别名 `HATT`） |
| `Model_Train_Set.py` | 一折训练：分块梯度累加、按验证集 r 早停、patience 300、返回 4 元组 |
| `Main_CV.py` | `Experiments` 类（三套 CV） + `__main__`（固定配置 + 数据集循环） |
| `utils.py` | 折划分、指标、分块、`parse()` |
| `Get_result.py` | 把 `Result/` 汇总成 `All_result.xlsx` |

## 7. 单变量参数分析

`Main_CV.py` 内置"一次只扫一个参数"的模式：跑某个参数时，**其余超参全部保持 `parse()` 的默认值**，不构成网格。

```bash
python Main_CV.py --sweep                          # dry-run：打印 8 个参数的候选值与总运行数，然后退出
python Main_CV.py --sweep bio_residual_scale       # 只扫 bio_residual_scale 的 5 个值
python Main_CV.py                                  # 不加 --sweep：单个默认配置跑三套 CV
```

每个取值当作一个独立"模型名"，结果落盘到：

```
Result/<参数>=<取值>/result_CV_cell/<数据集>.txt
Result/<参数>=<取值>/result_CV_triplet_1/<数据集>.txt
Result/<参数>=<取值>/result_CV_drug_combination/<数据集>.txt
```

每个取值跑完会打印一行汇总，便于横向比较：

```
[汇总] bio_residual_scale=0.3 | ONEIL | CV_cell 0.2290/0.5105 | triplet 0.6333/0.7962 | comb 0.4367/0.6655
```

### 扫描表（共 8 个参数、30 个取值）

| 参数 | 默认值 | 候选值 | 需新跑 |
|---|---|---|---|
| `bio_residual_scale` | 0.5 | 0.3 / 0.4 / 0.5 / 0.6 / 0.7 | 4 |
| `alpha` | 0.5 | 0.1 / 0.3 / 0.5 / 0.7 / 1.0 | 4 |
| `L2` | 1e-4 | 1e-5 / 1e-4 / 1e-3 / 1e-2 | 3 |
| `lr` | 1e-3 | 3e-4 / 1e-3 / 3e-3 | 2 |
| `factor_dim` | 100 | 64 / 100 / 128 | 2 |
| `nlayer` | 2 | 1 / 2 / 3 | 2 |
| `dec_dim` | 512 | 256 / 512 / 768 | 2 |
| `single_drug_loss_beta` | 0.5 | 0.5 / 1.0 / 2.0 / 5.0 | 3 |
| **合计** | | **30 个取值** | **22** |

默认值本身不重复跑：默认配置的结果已在 `RAHMT-4-1` 里，所以实际只需 **22 次新运行**。

### 判据

| 用途 | 用哪一列 |
|---|---|
| **主判据** | `CV_triplet_1` 与 `CV_drug_combination` 的 **R²**（量级 0.6 / 0.4，跑间稳定，差 0.02 就有意义） |
| **护栏** | `CV_cell` 只要求不显著变差即可 —— 它的**跑间噪声约 ±0.04**，跨种子标准差约 0.09，不适合当主判据 |

### 为什么用"单变量"而不是网格

- 8 个参数做成网格是 `5×5×4×3×3×3×3×4 ≈ 32,400` 组，不可行
- 单变量是 `Σn = 30` 组，只需 22 次新运行（ONEIL 每值约 25 分钟）
- 一次只动一个参数，差异才能归因到该参数身上；网格结果里各参数效应会互相混淆
- 代价：抓不到交互效应。若两个参数的最优点可能互相影响（例如 `factor_dim` 与 `dec_dim`），需在拿到单变量结论后再补一轮二维交叉

### 执行建议

1. 先只跑 **ONEIL**（`data_set_names = ['ONEIL']`，已默认），用主判据筛出每个参数的候选最优点
2. 把 `data_set_names` 改成 `['ONEIL', 'ALMANAC']` 对筛出的最优值做二次确认
3. 种子：每个取值内部各折前都会 `set_seed_all(0)`，保证不同取值之间可比；单次结果仍有约 0.003~0.006 的跑间噪声，结论性差异建议 ≥0.02

### 在 PyCharm 里直接点 Run（推荐方式）

**不需要任何命令行参数**：`Main_CV.py` 顶部有两个模块级开关，点 Run 就按它们执行。

```python
# Main_CV.py 的 __main__ 最前面
RUN_SWEEP_ALL = True     # True = 依次跑完 8 个参数的全部取值（全量扫描）
                         # False = 只跑默认配置一次（等价于以前的单次实验）
COOLDOWN_SEC  = 600      # 每个参数跑完休眠多少秒降温（600 = 10 分钟）
```

| 想做的事 | 怎么做 |
|---|---|
| 跑全量单变量扫描（30 组，约 13.7 小时） | 保持 `RUN_SWEEP_ALL = True`，直接点 Run |
| 只跑单个默认配置 | 改成 `RUN_SWEEP_ALL = False`，点 Run |
| 临时改降温时间 | 改 `COOLDOWN_SEC`（单位秒，`0` = 不降温） |
| 只扫某一个参数 | Run Configurations → Parameters 填 `--sweep bio_residual_scale` |
| 看候选值清单不跑 | Parameters 填 `--sweep` |

启动后会先打印一个 banner，用来一眼确认本次在跑什么：

```
============================================================
 模式        : 全量单变量扫描（RUN_SWEEP_ALL=True）
 参数个数    : 8        总运行组数: 30
 参数间降温  : 600 秒（10 分钟）
 预计总耗时  : 约 13.7 小时（30 组 × 25 min + 7 次降温）
 数据集      : ONEIL
 结果目录    : ./Result/<参数>=<值>/result_<CV>/<数据集>.txt
 断点续跑    : 已存在的结果自动跳过
============================================================
```

### 中途停止后怎么继续

**直接再点一次 Run 就行，会自动续跑。**

- 每个 `(参数, 取值, CV, 数据集)` 的结果文件若**已存在且非空**，会打印 `[跳过] … 已存在` 并跳过，不再训练
- 整组（3 套 CV）都被跳过时，连 102 MB 的数据缓存都不会加载，也不会空睡降温
- 所以「Ctrl+F9 停掉 → 再点 Run」可以在任意时刻中断/恢复，最多损失当前这一折

### 几个注意点

1. **建议关闭系统睡眠**（Windows 设置 → 电源），13.7 小时里睡一次就断了；就算断了也能续跑，但会白白浪费一段降温时间。
2. PyCharm 控制台有缓冲，代码里所有进度打印都带了 `flush=True`，进度会实时刷新。
3. 脚本用 `redirect_stderr` 把 deepchem 在 import 期打印的几十行 `No normalization for ...` 收走了 —— 那些是无害的警告，收走只是为了让 banner 一开跑就能看到。
4. 若在 5090 之外的小显存机器上跑，记得把 `DEFAULT_CHUNK_SIZE`（`utils.py` 顶部）调小，见该处注释的显存分档表。
