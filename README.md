# 在线社区隐性叙事识别

> **GitHub 使用说明**　主分支提供项目源码、配置、测试和示例。原始语料、逐帖结果、人工修正库、模型权重和本机环境保存在[加密分卷](https://github.com/HoshimachISuiseiCyan/HiddenNarrative/releases)中，解密密钥由项目所有者离线保管。文档中指向本地数据和历史结果的链接需要恢复快照后才能访问。
>
> 只想试用单帖检查时，可在 Windows 上安装 Python 3.13，双击 [函数 2.3 的启动脚本](function2/2.3/start.bat)。首次启动需要联网下载依赖、Qwen3.5-4B 量化权重和推理运行库。其他模块的训练与测试需要对应的本地数据。另见[函数二子系统](function2/子函数说明.md)。

当前版本用五个独立训练的标注函数检查单条中文帖子。每个函数用字符级 TF-IDF 和逻辑回归学习该任务的样本，输入只需要帖子正文。

函数一独立应用位于 [function1](function1/README.md)。双击其中的 `start.bat` 启动 RoBERTa 片段识别，原根目录的 `start_direct_insult.bat` 也会打开同一应用。

函数二独立应用位于 [function2](function2/README.md)。双击其中的 `start.bat` 可单独识别和测试谐音与表情伪装的攻击。

## 在 Windows 上更新 GitHub

仓库维护者可在项目根目录双击以下脚本。

| 想做的事 | 运行脚本 | 上传内容 |
| --- | --- | --- |
| 日常更新代码 | [上传代码到GitHub.bat](上传代码到GitHub.bat) | 自动提交并推送到 `main`，包括已跟踪的修改和删除。新增文件会列出，确认可公开后输入 `Y`。 |
| 备份全部本地文件 | [完整上传到GitHub.bat](完整上传到GitHub.bat) | 先更新代码，再把工作目录（根目录 `.git` 除外）压缩、加密、分卷上传。核对全部附件的大小和 SHA-256 后发布新 Release。 |

两者都使用 Git Credential Manager 中的 GitHub 登录信息，只推送到本仓库的 `main` 分支，不会强推。请勿在公开源码、配置或文档中写入真实帖子、口令或令牌。脚本会拦截常见密钥、二进制和超过 4 MiB 的公开文件，但内容仍需自行确认。可在 PowerShell 运行 `.\上传代码到GitHub.bat --check` 仅做本地检查。

完整备份前请关闭训练、标注等正在写入项目的程序，并为分卷预留空间。首次快照的密文约 13.65 GiB。上传中断后，重新双击完整上传脚本会优先续传上次已打包的快照。续传期间的新修改需在完成后再上传。打包阶段中断则重新打包。成功后自动释放临时分卷占用的空间。

完整上传使用 Windows、Python 3.11+、`requests`、`zstandard` 和本机配置的 age。请将 `%USERPROFILE%\.hidden-narrative-keys` 保存在项目外，另做安全的离线备份。**丢失私钥将无法解密**。恢复时请从[对应的 Release](https://github.com/HoshimachISuiseiCyan/HiddenNarrative/releases) 下载该版本的 `restore_snapshot.py`，按发布说明还原到全新目录。本仓库的恢复脚本默认指向首个快照。

## 启动

- 双击 `run_project.bat` 跑基础测试、补齐未训练的函数、生成弱标签，并用 COLD 人工标注训练和评估最终分类器。
- 双击 `start_visual_system.bat` 打开网页。「标注函数检查」可独立重训、试用函数并下载逐帖测试结果。「项目总览」可检查一条帖子在全部五个函数上的投票、融合结果和最终分类器判断。「最终分类器」可查阅和下载训练与测试材料。

## 函数目录和训练材料

函数一的五票基线位于 `function1/baseline/`，函数二的五票基线位于 `function2/baseline/`，其余三个函数位于 `src/labeling/functions/`。各函数的 `function.py` 定义训练数据映射和投票方向。第一次训练会生成 `data/train.csv` 和 `data/test.csv`，之后直接使用这两个文件。表中 `text` 是正文，`label=1` 表示具有该函数负责的线索，`label=0` 表示训练反例。反对攻击函数中，目标线索的训练标签为 `1`，命中后实际投非风险票 `0`。

| 目录 | 命令使用的名称 | 首次训练材料 |
| --- | --- | --- |
| `function1/baseline` | `lf_direct_insult` | ToxiCN-MM 2.0 的正文一般冒犯作为直接侮辱的近似标签，非有害样本为反例。沿用原始训练和测试划分 |
| `function2/baseline` | `lf_variant_attack` | ToxiCloakCN 的谐音、表情改写。正例是改写后的有害帖，反例含原帖和无害改写，同一原帖与全部变体按组划分 |
| `individual` | `lf_individual_attack` | COLD 细分类别 `1` 个人攻击 |
| `group` | `lf_group_derogation` | COLD 细分类别 `2` 群体攻击 |
| `counterspeech` | `lf_counterspeech` | COLD 细分类别 `3` 反偏见，作为反对攻击的近似标签 |

后三项按细分类别从 COLD 的 `test.csv` 重新划分内部训练集和测试集，训练约占四分之三。实验记录中应注明这个划分，整份 COLD 官方测试文件已经用于训练三个函数。各模型报告衡量在各自测试集上发现目标线索的表现，弃权计作未发现。变体测试使用生成式改写，效果以这些改写为准。

修改单个函数的 CSV 后，可从项目根目录重训对应函数。

```powershell
python scripts/train_labeling_functions.py --function lf_individual_attack
```

执行 `python scripts/train_labeling_functions.py` 会重训五个函数。每个函数目录保存 `model.joblib`、测试指标 `report.json` 和逐帖结果 `test_predictions.csv`。

## 三值投票和融合

- `1` 支持风险。前四个函数发现自身负责的线索时投这一票。
- `0` 支持非风险。反对攻击函数发现自身负责的线索时投这一票。
- `-1` 弃权。模型证据不足时投这一票。

融合逻辑单独位于 `src/labeling/fusion/majority.py`。忽略弃权，比较有效风险票和非风险票。平票或票数不足时输出 `-1`。最少有效票数可在 `config/config.yaml` 的 `labeling.min_votes` 修改。目前只有反对攻击函数能投非风险票，普通帖也可能得到弃权。


## 最终分类器

五个标注函数先各自对帖子投票。最终分类器只把这五张票作为输入，使用人工标注的整帖标签作为目标。分类器对五张离散票做独热编码，再用逻辑回归学习票型与风险标签的关系。帖子原文和来源随样本保存供查阅。新帖子先产生五张票，最终分类器再给出 `0` 或 `1`。

默认使用 COLD 的 `train.csv` 训练、`dev.csv` 测试。数据清洗会去掉与五个标注函数训练或测试材料重复的正文，最终分类器的训练与测试也按正文去重。重新训练任一标注函数后，需重新训练最终分类器以适配新票源。

也可以在网页选择「自有人工标注 CSV」，使用 `data/manual/manual_labeled.csv`。至少提供 `id,text,label`，标注为 `0` 非风险或 `1` 风险。可填 `source` 记录来源，未填时使用文件名。系统按人工标签分层留出测试集。自带的人工标注 CSV 是 `demo_only` 示例。

「最终分类器」页按训练集、测试集和来源查看数据，可搜索原文或编号并导出 CSV。完整数据通常保存于 `results/final_vote_classifier/posts.csv`。若该文件被 Excel 或 WPS 占用，本次数据会另存为带日期与编号的 CSV，页面显示实际文件路径。

## 无人工标注的帖子

待标注帖子放在 `data/raw/raw_posts.csv`，需要 `id,text` 两列。批量脚本默认将五个投票列和多数融合的 `weak_label` 写到 `data/processed/learned_weak_labeled.csv`。最终分类器的训练使用人工标签。

```powershell
python scripts/generate_weak_labels.py
python scripts/train.py
python scripts/train.py --manual
python scripts/evaluate.py
python scripts/predict.py --text "输入待检查的帖子"
```

## 最终分类器（无人工标注）

打开独立的「最终分类器（无人工标注）」页面。模块读取已有的帖子和五票，经相同的多数投票规则生成弱标签。融合为 0 或 1 的训练帖用于训练，-1 弃权帖跳过。模型从 **正文** 预测 **融合弱标签**，使用类别权重缓解两类弱标签的数量差异。该版本使用人工标注对留出的测试帖评分。

默认复用「最终分类器」已保存的共享投票快照及其训练、测试划分。也可选择已生成的批量投票 CSV，此时从有效弱标签帖中分层留出测试集。留出集一致率衡量模型与有效弱标签的一致程度。页面可单条预测、查看或导出逐帖数据。模型保存到 `results/final_weak_classifier/model.joblib`。点击「运行人工测试」可查看人工测试指标、混淆矩阵及误报漏报明细，并导出 CSV。重训后可重新评估。

```powershell
python scripts/train_weak_classifier.py
python scripts/train_weak_classifier.py --input data/processed/learned_weak_labeled.csv
python scripts/evaluate_weak_classifier.py
```

## 五个函数使用本地大模型

打开「标注函数检查」，选择「本地大模型」，可单独运行任一函数，或一次查看五张票和多数融合结果。一次检查或批量任务共用一份 Qwen2.5-3B-Instruct Q4_K_M，结束时释放显存。各函数目录内的 `prompt.txt` 定义判定标准，`examples.json` 保存正反例。内部判断有或无，由各函数映射为整数票。

批量标注示例：

```powershell
python scripts/generate_weak_labels.py --backend local-llm --input data/demo/learned_function_posts.csv
```

默认结果为 `data/processed/local_llm_votes.csv`。权重和 Vulkan 推理程序位于 `models/local_llm`，配置在 `config/config.yaml` 的 `local_llm` 段。模型来自 [Qwen 官方量化模型](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF)，运行程序来自 [llama.cpp b13024](https://github.com/ggml-org/llama.cpp/releases/tag/b13024)。本模式使用独立提示词，字符模型的测试报告仅对应字符模型。

## 下一版五个标注函数的设计定稿

每个函数只读一条帖子，可以同时命中多个线索。对象可记为个人、群体、两者或不明，供查错和分组评估。只知道攻击对象是谁，不能说明这句话有风险。例如“你提交的表格少了一列”针对个人，但只是指出具体问题。

| 函数 | 负责判断的线索 | 本地训练材料与模型 |
| --- | --- | --- |
| ① 直接侮辱片段 | 圈出原文中直接贬损人的词或短语，保留原文位置。对某项工作的具体批评是重要反例。 | 沿用 `function1` 的种子片段、未标注帖和片段分类头。底座 `thu-coai/roberta-base-cold` 的官方输出含义是广义冒犯，片段位置来自本项目的分类头。[模型说明](https://huggingface.co/thu-coai/roberta-base-cold) |
| ② 谐音与表情伪装的攻击 | 同时要求有攻击含义，且与攻击有关的用词或对象被谐音字、emoji 替换。普通谐音梗、正常表情和原写攻击都是此函数的反例。 | 用 ToxiCloakCN 的 `base_data.tsv` 与 `Only_Keywords` 两种改写配对，选发生实际替换的样本；改写继承的毒性标签作为弱标签。用 `ShannonAI/ChineseBERT-base` 的字音、字形表示训练独立分类头，同时单独保留原文 emoji 码位特征。[模型](https://huggingface.co/ShannonAI/ChineseBERT-base) · [数据来源](https://aclanthology.org/2024.emnlp-main.345/) |
| ③ 居高临下式贬低 | 识别表面夸奖、同情或照顾，实际表达低期待、优越感或否定他人自主能力的说法。用平等的尊重和帮助作反例。 | 用 CCPC 的“文本”预测“最终标注”。按原论文，0 表示没有这类贬低，1、2、3 是该类贬低的三档强度，二分类合为正例。训练文件含 1,722 条正例、7,395 条反例。用 `hfl/chinese-roberta-wwm-ext` 训练独立分类头。单靠正文无法辨别的样本保留为待核对。[数据及论文](https://github.com/dut-laowang/CCPC) · [模型](https://huggingface.co/hfl/chinese-roberta-wwm-ext) |
| ④ 基于身份的歧视与排斥 | 识别作者因地域、性别等身份，把负面特性强加给人，或主张排斥、差别对待。攻击可以指向个人，也可以指向整个群体。单纯提及身份是反例。 | 用 STATE-ToxiCN 的 `train.json`，遍历每组 Target、Argument、Group、hateful。有 hate 标记且能确认指向身份的四元组提供正例，明确 non-hate 的帖子提供反例；仅有 others 且身份关系不明时跳过。复用 COLD 底座，单独训练整帖分类头。[数据及标注定义](https://aclanthology.org/2025.findings-acl.532/) |
| ⑤ 明确反对歧视的立场 | 判断作者是否明确否定偏见、替被歧视者辩护。只引用别人的话、仅介绍争议或立场不明时弃权。 | 用 CDial-Bias，取 `context=0` 的答句 `a`。目标是 `attitude=1`（反偏见），其余有明确说明的类别用作“没有表达反偏见”的对照。训练文件筛得 210 条反偏见答句，验证和测试各 33、23 条。沿用③的预训练底座，另存独立的立场分类头。[标签说明](https://github.com/para-zhou/CDial-Bias) |

**投票。** ①至④是风险证据，明确命中投 `1`，其余弃权 `-1`。⑤明确命中投 `0`，其余弃权。各任务训练集里的负例只表示缺少该函数的线索。①独立界面的“0 未检出直接侮辱”接入融合时映射为 `-1`。保留五张原始票。生成弱标签时，有效票同向就采用该方向；正反冲突或全部弃权时记为 `-1`。例如，引用群体辱骂再明确反驳，可能同时触发①和⑤，进入待核对集合。

**独立训练与比较。** 各函数分别保存训练数据、验证阈值、分类头和测试结果。使用数据集的训练部分学习、验证部分选阈值；没有验证集的从训练部分划出。按规范化原文及其改写家族去重，避免同帖或跨库转载同时出现在训练和评价中。五个函数标注新帖得到弱票。对各函数分别报告命中票的精确率、召回率和覆盖率，①另报片段 F1。比较新旧方案时，共用一批独立人工标注的整帖，用相同融合规则，同时报告总体表现、隐性攻击召回率、正常帖误报率与弃权率。原五票实验已经使用过 COLD 官方测试文件的细类，比较时另取独立测试帖。
