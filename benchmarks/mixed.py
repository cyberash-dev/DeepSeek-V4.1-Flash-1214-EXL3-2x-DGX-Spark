import json
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from threading import Barrier
from time import monotonic
from urllib.request import ProxyHandler, Request, build_opener

TOPICS = (
    "переработки отходов", "архитектуры", "почты", "железных дорог",
    "энергетики", "навигации", "кино", "типографий",
)
STREAMS = 2 * len(TOPICS)
API = "http://127.0.0.1:18888/v1/chat/completions"


def _request(index: int, seed: int) -> Request:
    subject = TOPICS[index // 2]
    if index % 2 == 0:
        prompt = (
            f"Напиши подробную статью по-русски об истории {subject} в Европе и Азии с XIX века "
            "до наших дней. Не меньше 1500 слов."
        )
    else:
        prompt = (
            f"Write a typed Python class for a {subject} catalog. Implement search, pagination, "
            "sorting and importing from CSV. Include detailed tests. Return code only."
        )
    body = {
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7,
        "top_p": 0.95,
        "seed": seed,
        "max_tokens": 256,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    return Request(API, json.dumps(body).encode(), {"Content-Type": "application/json"})


def _completion(index: int, base_seed: int, gate: Barrier) -> tuple[int, float, float]:
    request = _request(index, base_seed + index)
    client = build_opener(ProxyHandler({}))
    gate.wait(timeout=30)
    first = last = count = None
    with client.open(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(f"Client {index}: server reported an error")
            if event.get("usage"):
                count = event["usage"].get("completion_tokens")
            if any((choice.get("delta") or {}).get("content") for choice in event.get("choices", [])):
                last = monotonic()
                if first is None:
                    first = last
    if not isinstance(count, int) or not 128 <= count <= 256:
        raise ValueError(f"Client {index}: expected completion_tokens between 128 and 256")
    if first is None or last is None or last <= first:
        raise ValueError(f"Client {index}: no measurable decode interval")
    return count, first, last


def main() -> None:
    runs = []
    for seed in (12140, 12240, 12340):
        gate = Barrier(STREAMS)
        with ThreadPoolExecutor(max_workers=STREAMS) as workers:
            jobs = [workers.submit(_completion, index, seed, gate) for index in range(STREAMS)]
            samples = [job.result() for job in jobs]
        window = max(last for _, _, last in samples) - min(first for _, first, _ in samples)
        runs.append(sum(count - 1 for count, _, _ in samples) / window)
    print(json.dumps({"streams": STREAMS, "runs": runs, "median_aggregate_tok_s": median(runs)}))


if __name__ == "__main__":
    main()
