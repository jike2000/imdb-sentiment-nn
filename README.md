# IMDb 影评情感分类

用 TF-IDF 提取英文影评的文本特征，再用 PyTorch 前馈神经网络判断影评是正面还是负面。推送到 `main` 或 `master` 后，GitHub Actions 会训练模型、验证预测，并把模型产物上传到 Hugging Face 模型仓库。

## 数据

把课程提供的 `imdb_balanced_10k.csv` 或 `imdb_top_500.csv` 放入 `data/`。默认优先使用 10,000 条版本。两份文件都存在时，可在本地用 `--data` 指定文件，在 GitHub 仓库中保留本次训练所用的那一份。

若暂时没有课程 CSV，`prepare_data.py` 会从 Stanford IMDb 官方训练集固定随机抽取 5,000 条正评和 5,000 条负评，保存为 `data/generated/imdb_balanced_10k.csv`。这份可复现样本与课程原始 CSV 的内容可能不同。GitHub Actions 只在两份课程文件均缺失时抽样。 [Stanford IMDb 数据来源](https://ai.stanford.edu/~amaas/data/sentiment/) · [数据集论文](https://aclanthology.org/P11-1015/)

## 本地运行

使用 Python 3.11 或 3.12。从项目目录运行以下命令。已有课程 CSV 时，跳过 `prepare_data.py`。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -m pip install -r requirements.txt
python prepare_data.py
python train.py
python predict.py "The acting was excellent and the story was moving."
```

训练前会删除重复影评，排除标签冲突的重复影评，并按正负标签分层切出 20% 作为测试集。TF-IDF 词表仅由训练集拟合。训练会在 `model/` 中保存四个主要文件。

| 文件 | 内容 |
| --- | --- |
| `model.pt` | 前馈神经网络权重 |
| `vectorizer.pkl` | 已拟合的 TF-IDF 向量器 |
| `config.json` | 模型结构、训练配置、数据摘要和源提交 |
| `metrics.json` | 测试集准确率、Macro F1、样本数和混淆矩阵 |

训练还会生成一份模型卡。已有 Hugging Face 产物时，下载权重、向量器和配置到同一目录，再用 `python predict.py "影评文本" --model-dir <目录>` 加载。只加载来自自己或可信发布者的 `vectorizer.pkl`。

## GitHub Actions 部署

1. 在 GitHub 仓库的 **Settings → Secrets and variables → Actions → Variables** 新建 `HF_REPO_ID`，值为 Hugging Face 模型仓库 ID，例如 `你的用户名/imdb-sentiment-nn`。
2. 在同一页的 **Secrets** 新建仓库 Secret `HF_TOKEN`，值为 Hugging Face 的写入令牌。工作流也可以在目标模型仓库尚未创建时自动创建它。
3. 推送到 `main` 或 `master` 触发 `train-and-upload.yml`。也可以在 **Actions** 手动运行。看到运行成功后，在 Hugging Face 模型仓库的 **Files and versions** 核对产物。
4. 将 GitHub 项目仓库和 Hugging Face 模型仓库的链接提交到微信群。
