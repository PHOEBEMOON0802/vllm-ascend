# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the GSM8K concurrency matrix of vllm-project/vllm#71185 against a dedicated server."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from urllib.request import Request, urlopen

import regex as re

MATRIX = [(1, 200), (8, 400), (32, 660)]
PREFIX = "vllm:spec_decode_num_"


def read_metrics(text):
    counters = {}
    for line in text.splitlines():
        if not line.startswith(PREFIX):
            continue
        metric, raw = line.rsplit(" ", 1)
        name = metric[len(PREFIX) :].split("{", 1)[0]
        if name == "accepted_tokens_per_pos_total":
            position = re.search(r'position="(\d+)"', metric)
            if not position:
                continue
            name = "pos_" + position.group(1)
        if name in ("drafts_total", "accepted_tokens_total", "draft_tokens_total") or name.startswith("pos_"):
            counters[name] = counters.get(name, 0) + int(float(raw))
    return counters


def measure(before, after, output, seconds):
    delta = {key: value - before.get(key, 0) for key, value in after.items()}
    if any(value < 0 for value in delta.values()):
        raise RuntimeError("Server metrics reset during the benchmark.")
    drafts = delta.get("drafts_total", 0)
    accepted = delta.get("accepted_tokens_total", 0)
    return {
        "seconds": seconds,
        "output_tokens_per_s": sum(row["tokens"] for row in output) / seconds,
        "numeric_match": sum(row["correct"] for row in output) / len(output),
        "truncated": sum(row["finish_reason"] == "length" for row in output),
        "rounds": drafts,
        "pooled_acceptance_length": 1 + accepted / drafts if drafts else None,
        "per_position": {k: v / drafts for k, v in delta.items() if k.startswith("pos_")} if drafts else {},
        "counter_deltas": delta,
    }


def last_number(text):
    values = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return Decimal(values[-1]) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen")
    parser.add_argument("--data", type=Path, help="Local GSM8K test JSONL with question and answer fields.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--target-only", action="store_true")
    args = parser.parse_args()
    if args.data:
        samples = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        from datasets import load_dataset

        samples = list(load_dataset("openai/gsm8k", "main", split="test"))
    matrix = [(1, 2)] if args.smoke else MATRIX
    if len(samples) < max(count for _, count in matrix):
        raise ValueError("Too few examples for the selected benchmark.")
    args.out.mkdir(exist_ok=True, parents=True)

    def request(endpoint, payload=None):
        req = Request(
            args.url.rstrip("/") + endpoint,
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload).encode() if payload is not None else None,
        )
        with urlopen(req, timeout=1800) as response:
            return response.read().decode()

    def generate(idx):
        sample = samples[idx]
        result = json.loads(
            request(
                "/v1/chat/completions",
                {
                    "model": args.model,
                    "temperature": 0,
                    "max_tokens": args.max_tokens,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": sample["question"]}],
                },
            )
        )
        choice = result["choices"][0]
        answer = choice["message"]["content"]
        if not answer:
            raise RuntimeError(f"Empty response for sample {idx}")
        gold = last_number(sample["answer"].split("####")[-1])
        return {
            "index": idx,
            "tokens": result["usage"]["completion_tokens"],
            "text": answer,
            "finish_reason": choice["finish_reason"],
            "correct": gold is not None and last_number(answer) == gold,
        }

    served = json.loads(request("/v1/models"))["data"]
    if args.model not in [entry["id"] for entry in served]:
        raise RuntimeError(f"Missing served model {args.model}")
    for concurrency, count in matrix:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(generate, range(concurrency)))
            before = read_metrics(request("/metrics"))
            start = time.perf_counter()
            output = list(pool.map(generate, range(count)))
            elapsed = time.perf_counter() - start
            after = read_metrics(request("/metrics"))
        report = measure(before, after, output, elapsed)
        report.update(concurrency=concurrency, requests=count, max_tokens=args.max_tokens, model=args.model)
        print(json.dumps(report), flush=True)
        path = args.out / f"c{concurrency}.json"
        path.write_text(
            json.dumps({"summary": report, "outputs": output}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if bool(report["rounds"]) == args.target_only:
            raise RuntimeError("Unexpected draft counter. Check --target-only, speculation and /metrics.")


if __name__ == "__main__":
    main()
