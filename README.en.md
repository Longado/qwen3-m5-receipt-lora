# Fine-tuning Qwen3-1.7B on an Apple M5

[中文](README.md)

I fine-tuned Qwen to pick the line in a job application message that asks the applicant to act. A request to confirm an interview should return its line number. A message about the employer's own next steps should return `0`.

The release contains a **0.92 MB MLX LoRA adapter**. The 4-bit Qwen3-1.7B base was frozen during training. Only 229,376 attention parameters in the final four layers were trained, using examples assembled from authored English and Chinese sentences.

## Try it on a Mac

On an Apple Silicon Mac, run the commands below. The first run downloads the pinned base from Hugging Face. Inference runs locally.

```sh
git clone https://github.com/Longado/qwen3-m5-receipt-lora.git
cd qwen3-m5-receipt-lora
python3 -m venv .venv
source .venv/bin/activate
python -m pip install mlx-lm==0.31.3
python predict.py 'Please open the file to confirm your details.'
```

This prints `1` for the first line. Supply one to nine lines as separate arguments. The default source is an incoming employer message. Use `--source portal` for a portal notice or `--source outbound` for a message sent by the applicant.

## Results

Round 3 was selected using 46 development examples, then evaluated on 51 real excerpts excluded from adapter training and selection. Each prediction was constrained to zero or a valid line number. Of the 51 excerpts, 33 contained no applicant action.

| Method | Correct / 51 | False alarms / 33 |
| --- | ---: | ---: |
| Base Qwen3-1.7B | 13 | 33 |
| With this adapter | 36 | 8 |
| Existing receipt checker | 50 | 0 |

The adapter cut false alarms by 25. It found the correct line in 11 of the 18 actionable messages, down from 13 with the base model. The existing checker had previously used these labelled materials, so its score is a retrospective comparison. Only aggregate scores are shared. The real messages remain private.

[Pinned MLX base](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/tree/3b1b1768f8f8cf8351c712464f906e86c2b8269e) · [Original Qwen model](https://huggingface.co/Qwen/Qwen3-1.7B) · [Apache 2.0 license](LICENSE)
