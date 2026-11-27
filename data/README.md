# IMDb 数据目录

将课程提供的 `imdb_balanced_10k.csv` 或 `imdb_top_500.csv` 放在此目录。CSV 需使用 UTF-8 编码，并包含影评和情感标签两列。

- 影评列支持 `review`、`text`、`sentence` 或 `comment`。
- 标签列支持 `sentiment`、`label`、`target` 或 `polarity`。
- 标签支持 `negative` / `positive`、`neg` / `pos`、`0` / `1`。

从项目根目录运行 `python prepare_data.py` 可在 `data/generated/` 生成 Stanford IMDb 的平衡 10,000 条样本，已有输出文件时脚本会退出。已有官方压缩包时可以用 `python prepare_data.py --archive <压缩包路径>`。
