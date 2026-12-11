"""Time to first token on a long prompt while the adapter scale changes.

Sends the same long synthetic prompt once per scale in --scales (e.g. 0,1.5,0,1.5)
with max_tokens 1 and prints, per request, the wall time and how many prompt
tokens the server had to read (timings.prompt_n; small = served from cache).

    uv run python scripts/bench_switch.py --url http://127.0.0.1:8766 \
        --prompt-tokens 30000 --scales 0,1.5,0,1.5
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request

TIMEOUT_S = 900
ADAPTER_ID = 0
# One numbered line is about 21 tokens for the Qwen4 tokenizer (measured).
TOKENS_PER_LINE = 21


def long_prompt(tokens: int) -> str:
    lines = (
        f"Line {i}: the archive keeps record {i * 7 % 1009} in shelf {i % 97}."
        for i in range(tokens // TOKENS_PER_LINE)
    )
    return "\n".join(lines) + "\n\nReply with the single word OK."


def request_body(prompt: str, scale: float) -> dict:
    body: dict = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if scale != 0:
        body["lora"] = [{"id": ADAPTER_ID, "scale": scale}]
    return body


def timed_request(url: str, prompt: str, scale: float) -> tuple[float, int]:
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(request_body(prompt, scale)).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        reply = json.load(resp)
    return time.perf_counter() - started, int(reply["timings"]["prompt_n"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True, help="llama-server base URL")
    parser.add_argument("--prompt-tokens", type=int, default=30000)
    parser.add_argument("--scales", default="0,1.5,0,1.5")
    args = parser.parse_args()
    prompt = long_prompt(args.prompt_tokens)
    for scale in (float(s) for s in args.scales.split(",")):
        seconds, read = timed_request(args.url, prompt, scale)
        print(f"scale {scale}: {seconds:.1f} s, prompt tokens read {read}")


if __name__ == "__main__":
    main()
