# TaCL-CoMoE 四任务复现实验

基于 ChatGLM3-6B，用一个模型联合处理仇恨检测、命名实体识别、立场检测和多标签主题分类。本次完成 **1 轮训练、5,713 步参数更新和 14,988 条测试预测**。以下为本次单次运行的实测值，尚未逐项对齐论文设置，也没有进行消融或多随机种子实验。

## 测试结果

| 任务 | 测试条数 | 本次结果（百分制） | 计算口径 |
| --- | ---: | ---: | --- |
| 仇恨检测 | 3,912 | 75.12 | 两类 Macro-F1，仇恨类 F1 为 64.39 |
| 命名实体识别 | 3,383 | 61.79 | 实体级 Micro-F1，实体文本和类型均须匹配 |
| 立场检测 | 2,157 | 84.44 | 分人物计算两类 F1 的均值，再对三人取平均 |
| 主题分类 | 5,536 | 59.95 | Macro-F1，Micro-F1 为 71.24，计分 5,534 条 |

[完整评分](metrics.json) · [评分复核](evaluation_notes.md) · [逐条预测](test_predictions.json) · [训练参数](train_config.json) · [训练统计](train_results.json)

**两处影响解读的细节**

- 实体识别的原脚本按第一个冒号拆分实体与类型，并跳过零分类别，所得 Macro-F1 为 71.85。改按最后一个冒号切分、以真值的 7 类为准时，复核值为 56.47。两种解析下 Micro-F1 同为 61.79。保留了[原评分程序](eval.py)和[独立复核数据](ner_audit.json)，表中采用 Micro-F1。
- 主题分类有一条预测包含词表外类别 real_estate，另一条标准答案为空。脚本跳过这两条，原始预测仍全部保留。全测试集逐字相同 7,645 条，这个计数只用于核对输出。

## 训练过程

![每次记录的训练损失和最近 20 个记录点的滑动均值](loss.svg)

[下载 1,143 个原始记录点](training_loss.csv)。平均训练损失 0.7853，训练耗时约 3 小时 53 分。图中浅线是日志记录值，深线是最多 20 个记录点的滑动均值。训练损失不能代替验证集指标。

- 在两张 RTX 4090 上用 PyTorch DDP 训练，FP16，每卡批量 4，合计 8。训练文件 45,701 行，1 条目标为空，有效训练 45,700 条。
- 8 个专家，LoRA 秩 16，dropout 0.1。以生成损失为基础，加入 4 项权重各为 0.001 的对比损失，见 [run_paper_tacl.py](run_paper_tacl.py)。学习率初值 0.0002，训练种子 42。
- 每卡独立加载模型代码缓存，启用未用参数检测和非重入梯度检查点。全量预测使用 checkpoint-5713，按行号奇偶分至两卡，每卡 7,494 条、批量 8，种子 42 和 43。采用采样生成，top_p 为 0.7，温度 0.95，最多生成 512 个 token，重跑可能有差异。
- 合并时逐条核对输入、任务和样本编号。test_predictions.json 使用 JSON Lines 格式，每行一条，target 为模型生成内容。

## 如何复核

下载整个仓库并解压。在仓库根目录运行下列命令。第一步仅需 Python 3.10 或更高版本，不需要 GPU。评估可在独立环境中安装列出的两个依赖，生成新的复算文件。

```bash
python verify.py
python -m zipfile -e experiment.zip experiment
python -m pip install numpy==1.26.4 scikit-learn==1.3.0
python eval.py --pred-file test_predictions.json --truth-file experiment/chatglm3-moelora-new/datasets/test_all4true_tasks.json --output-file recomputed.json
```

## 权重与复现材料

运行 `python verify.py --restore` 可将 6 个 adapter.bin 分片还原到新目录 checkpoint-5713，脚本会先验证完整性。输出为 120,086,092 字节的适配器及配置。推理还需单独准备原始 ChatGLM3-6B 基座模型和 tokenizer.model，使用随实验包保存的模型代码。只在可信环境加载模型文件。

[experiment.zip](experiment.zip) 保留了本次实际使用的目录结构。建议先看首页和评分文件，再按需解压。

| 目录 | 内容 |
| --- | --- |
| chatglm3-moelora-new | 本轮使用的训练和测试数据、src、模型代码与配置、原项目许可 |
| repro_smoke | 正式运行入口、评估程序以及前期小样本试跑记录 |
| tacl_full_20261223_085723 | 双卡启动脚本、任务映射、训练日志、训练状态和最终适配器配置 |
| 该目录内的 predict_20261228_095619 | 两卡预测配置和日志、逐批保存脚本、合并和评估脚本、空标签清单 |
| notebooks | 两份运行笔记本，已清理输出和实例标识，保留调试过程 |

[运行环境版本](environment.txt) 来自本次服务器。原运行脚本记录了 /root/autodl-tmp 下的绝对路径。移植到其他机器时，需在副本中调整模型、缓存、数据和输出路径，使用新的输出目录。原始笔记本包含调试和启动单元格，请勿整本重复执行。正式训练从 tacl_full_20261223_085723 目录启动，参考 launch.json 及 dual.py。复核现有输出直接使用上面的命令即可。

## 来源与范围

基于课题组提供的项目代码、更新的模型实现和评估脚本完成。对比目标参考 [TaCL-CoMoE](https://github.com/wxr2847/TaCL-CoMoE)。本仓库供组内复核，代码、数据及模型沿用各自来源的使用条件。未打包第三方基座权重、优化器状态、中间检查点和重复缓存。
