"""Generation speed of a llama-server, with or without the abliteration adapter.

Sends one fixed chat request several times and prints the median generation
tokens per second reported by the server (timings.predicted_per_second).

    uv run python scripts/bench_tps.py --url http://127.0.0.1:8766 [--lora-scale 1.5] [--runs 3]
"""

from __future__ import annotations

import argparse
import json
import statistics
import urllib.request

PROMPT = "Write about 300 words on the history of Krakow."
MAX_TOKENS = 300
TIMEOUT_S = 600
ADAPTER_ID = 0


def request_body(lora_scale: float) -> dict:
    body: dict = {
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if lora_scale != 0:
        body["lora"] = [{"id": ADAPTER_ID, "scale": lora_scale}]
    return body


def generation_speed(url: str, lora_scale: float) -> float:
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(request_body(lora_scale)).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        reply = json.load(resp)
    return float(reply["timings"]["predicted_per_second"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True, help="llama-server base URL")
    parser.add_argument("--lora-scale", type=float, default=0.0)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    speeds = [generation_speed(args.url, args.lora_scale) for _ in range(args.runs)]
    print(
        f"lora scale {args.lora_scale}: median {statistics.median(speeds):.1f} tok/s "
        f"(runs: {', '.join(f'{s:.1f}' for s in speeds)})"
    )


if __name__ == "__main__":
    main()
