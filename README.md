# 在 Apple M5 上微调 Qwen3-1.7B

[English](README.en.md)

这是我在 M5 上做的小模型微调实验。给模型一段求职回执，它会选出需要申请人行动的那一行。例如，收到“请打开文件确认你的信息”，它应当选中这句。如果整封信都在说招聘方接下来会做什么，它应当回答 `0`。

下载内容是一个 **0.92 MB 的 MLX LoRA 适配器**。训练时固定 4 位 Qwen3-1.7B，只调整最后四层注意力中的 229,376 个参数。训练样本由人工编写的中英文句子组合而成。

## 在 Mac 上试一次

在 Apple Silicon Mac 上运行以下命令。首次运行会从 Hugging Face 下载训练时使用的基座，之后在本机处理输入。

```sh
git clone https://github.com/Longado/qwen3-m5-receipt-lora.git
cd qwen3-m5-receipt-lora
python3 -m venv .venv
source .venv/bin/activate
python -m pip install mlx-lm==0.31.3
python predict.py 'Please open the file to confirm your details.'
```

这个例子输出 `1`，表示第一行。可以传入 1 至 9 行，每行作为一个单独参数。默认按招聘方来信处理，申请系统通知用 `--source portal`，申请人自己发出的消息用 `--source outbound`。

## 实际效果

用 46 份开发样例选定第 3 轮适配器，再用 51 份未参与训练或选模的真实回执评估。每次只从 0 和有效行号中选一个。33 份回执没有待办，其余 18 份有待办。

| 方法 | 答对 / 51 | 无待办却误报 / 33 |
| --- | ---: | ---: |
| 原版 Qwen3-1.7B | 13 | 33 |
| 加上这个适配器 | 36 | 8 |
| 已有的回执检查器 | 50 | 0 |

微调后少了 25 次误报，但 18 份真有待办的回执只找对了 11 份，原版找对了 13 份。已有检查器此前使用过这批已标注材料，表中是回顾性比较。仓库只公开汇总成绩，真实回执保留在本地。

[固定版本的 MLX 基座](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/tree/3b1b1768f8f8cf8351c712464f906e86c2b8269e) · [Qwen 原模型](https://huggingface.co/Qwen/Qwen3-1.7B) · [Apache 2.0 许可证](LICENSE)
