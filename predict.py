"""Select an applicant action line using the released MLX adapter."""
import argparse
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_lm import load

INSTRUCTION = (
    "Read this job application excerpt for the applicant. Choose the numbered line that actually asks the "
    "applicant to do something. If several lines qualify, choose one. Optional requests count. "
    "A future action by the employer, an old or quoted example, an informational notice, and a request "
    "sent by the applicant to the employer are not tasks for the applicant. Answer 0 if there is no "
    "such request; otherwise answer its line number. Return just one digit."
)


SOURCE = {"inbound": "incoming employer message", "portal": "application portal", "outbound": "applicant's sent message"}


def digit_ids(tokenizer):
    ids = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
    if any(len(row) != 1 for row in ids) or len({row[0] for row in ids}) != 10:
        raise ValueError("The digit answers must be distinct single tokens")
    return [row[0] for row in ids]


def encode(tokenizer, c):
    if not 1 <= len(c["lines"]) <= 9:
        raise ValueError("An excerpt must have between one and nine lines")
    body = f"Source: {SOURCE[c['source']]}\n" + "\n".join(f"{i+1}. {s}" for i, s in enumerate(c["lines"]))
    messages = [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": body}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if not text.rstrip().endswith("</think>"):
        raise ValueError("Qwen's non-thinking generation prefix was not applied")
    return tokenizer.encode(text, add_special_tokens=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lines", nargs="+", help="One quoted argument per excerpt line")
    parser.add_argument("--source", choices=SOURCE, default="inbound")
    parser.add_argument("--model", help="Local directory containing the matching 4-bit base")
    args = parser.parse_args()
    if len(args.lines) > 9 or any(not s.strip() or len(s.splitlines()) != 1 for s in args.lines):
        parser.error("Supply 1 to 9 non-empty lines, each as a separate argument.")
    base = args.model or snapshot_download(
        "mlx-community/Qwen3-1.7B-4bit", revision="3b1b1768f8f8cf8351c712464f906e86c2b8269e"
    )
    adapter = Path(__file__).resolve().parent / "adapter"
    model, tokenizer = load(str(base), adapter_path=str(adapter))
    model.eval()
    tokens = encode(tokenizer, {"source": args.source, "lines": args.lines})
    if len(tokens) > 1024:
        parser.error("The formatted excerpt exceeds the 1024-token experiment window.")
    digits = digit_ids(tokenizer)[:len(args.lines) + 1]
    logits = model(mx.array([tokens]))[0, -1]
    print(mx.argmax(logits[mx.array(digits)]).item())


if __name__ == "__main__":
    main()
