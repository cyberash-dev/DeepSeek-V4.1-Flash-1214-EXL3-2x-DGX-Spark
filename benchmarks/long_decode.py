import argparse
import json
import re
import statistics
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

PROMPTS = {
    "ru": (
        "Напиши большой очерк по-русски о том, как в Москве менялся общественный транспорт в XX веке. "
        "Не меньше 1500 слов. Избегай повторов."
    ),
    "python": (
        "Implement a complete typed Python library with an LRU cache, capacity limit, TTL, "
        "thread safety, clear public API and unit tests. Return code only."
    ),
    "reason": (
        "В ряд стоят 30 стульев. Сколькими способами можно покрасить восемь из них так, чтобы между "
        "любыми двумя красными оставалось не меньше двух белых? Докажи ответ двумя способами "
        "и проверь его на Python."
    ),
    "technical": (
        "Объясни по-русски, как устроены B-деревья в СУБД, с примерами обхода, вставки, изменения "
        "и удаления узлов, разбором сложности и примерами на Go. Требуется подробное объяснение на 2500 слов."
    ),
    "systems": (
        "Write a complete idiomatic Rust implementation of a concurrent indexed priority queue "
        "with thread-safe updates, examples, tests and explanatory comments."
    ),
}


@dataclass(frozen=True)
class Measurement:
    scenario: str
    seed: int
    completion_tokens: int
    ttft_s: float
    decode_s: float
    tok_s: float
    tok_per_round: float
    token_sha256: str


def _measurement(events: Iterable[bytes], start: float, scenario: str, seed: int) -> Measurement:
    first = last = finish = None
    usage = metrics = {}
    for line in events:
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        event = json.loads(payload)
        if event.get("error"):
            raise RuntimeError(f"{scenario} seed {seed}: server reported an error")
        usage = event.get("usage") or usage
        metrics = event.get("tensorfold") or metrics
        for choice in event.get("choices", []):
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content"):
                last = time.monotonic()
                if first is None:
                    first = last
    if finish not in ("length", "stop"):
        raise ValueError(f"{scenario} seed {seed}: missing or invalid finish_reason")
    total = usage.get("completion_tokens")
    if not isinstance(total, int) or not 128 <= total <= 1024:
        raise ValueError(f"{scenario} seed {seed}: expected completion_tokens between 128 and 1024")
    rounds = metrics.get("rounds")
    if type(rounds) is not int or rounds < 1:
        raise ValueError(f"{scenario} seed {seed}: missing or invalid TensorFold rounds")
    digest = metrics.get("token_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError(f"{scenario} seed {seed}: invalid token digest")
    if first is None or last is None or last <= first:
        raise ValueError(f"{scenario} seed {seed}: no measurable decode interval")
    elapsed = last - first
    return Measurement(
        scenario, seed, total, first - start, elapsed, (total - 1) / elapsed,
        total / rounds, digest,
    )


def _endpoint(arguments: Sequence[str]) -> str:
    parser = argparse.ArgumentParser(description="Run the 15 sequential long decode requests.")
    parser.add_argument("--base-url", default="http://127.0.0.1:18888/v1")
    base_url = urlsplit(parser.parse_args(arguments).base_url)
    if base_url.scheme not in {"http", "https"} or not base_url.hostname or base_url.username is not None:
        raise ValueError("Expected an HTTP(S) API URL without credentials")
    if base_url.query or base_url.fragment:
        raise ValueError("Expected a base URL without a query or fragment")
    return base_url.geturl().rstrip("/") + "/chat/completions"


def _request(url: str, scenario: str, seed: int) -> Request:
    body = {
        "model": "DeepSeek-V4.1-Flash-1214",
        "temperature": 0.7,
        "top_p": 0.95,
        "seed": seed,
        "max_tokens": 1024,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": PROMPTS[scenario]}],
        "chat_template_kwargs": {"enable_thinking": scenario == "reason"},
    }
    return Request(
        url,
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )


def main(arguments: Sequence[str]) -> None:
    url = _endpoint(arguments)
    client = build_opener(ProxyHandler({}))
    runs: list[Measurement] = []
    for scenario in PROMPTS:
        for seed in (1400, 1401, 1402):
            request = _request(url, scenario, seed)
            start = time.monotonic()
            with client.open(request, timeout=360) as response:
                runs.append(_measurement(response, start, scenario, seed))
    print(json.dumps({
        "runs": [asdict(run) for run in runs],
        "median_tok_s": {
            name: statistics.median(run.tok_s for run in runs if run.scenario == name)
            for name in PROMPTS
        },
        "overall_tok_s": sum(run.completion_tokens - 1 for run in runs) / sum(run.decode_s for run in runs),
    }, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
