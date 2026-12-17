import json
import unittest
from collections.abc import Iterable, Sequence
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from unittest.mock import patch
from urllib.request import OpenerDirector, Request

import long_decode


def _reply() -> bytes:
    return (
        b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n'
        b'data: {"choices":[{"delta":{"reasoning_content":"hidden"}}]}\n'
        b'data: {"choices":[{"delta":{"content":"answer"}}]}\n'
        b'data: {"choices":[{"finish_reason":"length"}]}\n'
        b'data: {"usage":{"completion_tokens":1024}}\n'
        b'data: {"tensorfold":{"rounds":512,"token_sha256":"'
        + b"ab" * 32 + b'"}}\n'
        b'data: [DONE]\n'
    )


def _run(
    events: bytes, times: Iterable[float], arguments: Sequence[str] = ()
) -> tuple[list[Request], str]:
    requests: list[Request] = []
    output = StringIO()

    def respond(request: Request, timeout: int) -> BytesIO:
        requests.append(request)
        return BytesIO(events)

    with (
        patch.object(OpenerDirector, "open", side_effect=respond),
        patch("time.monotonic", side_effect=times),
        redirect_stdout(output),
    ):
        long_decode.main(arguments)
    return requests, output.getvalue()


def _seeds(requests: Sequence[Request]) -> list[int]:
    return [json.loads(request.data)["seed"] for request in requests]


def _schedule(requests: Sequence[Request]) -> list[tuple[str, bool]]:
    schedule = []
    for request in requests[::3]:
        body = json.loads(request.data)
        text = body.get("messages", [{"content": ""}])[0]["content"]
        thinking = body.get("chat_template_kwargs", {}).get("enable_thinking")
        schedule.append((text.partition(" ")[0], thinking))
    return schedule


class RequestTests(unittest.TestCase):
    def test_repeats_five_prompts_with_the_same_three_seeds(self) -> None:
        events = _reply()

        requests, _ = _run(events, range(45))

        self.assertEqual(_seeds(requests), [1400, 1401, 1402] * 5)

    def test_enables_thinking_only_for_the_math_prompt(self) -> None:
        events = _reply()

        requests, _ = _run(events, range(45))

        self.assertEqual(_schedule(requests), [
            ("Напиши", False), ("Implement", False), ("В", True),
            ("Объясни", False), ("Write", False),
        ])

    def test_requests_the_release_streaming_profile(self) -> None:
        events = _reply()

        requests, _ = _run(events, range(45))

        self.assertEqual(requests[0].full_url, "http://127.0.0.1:18888/v1/chat/completions")
        self.assertEqual(requests[0].get_header("Content-type"), "application/json")
        self.assertGreaterEqual(json.loads(requests[0].data).items(), {
            "model": "DeepSeek-V4.1-Flash-1214", "temperature": 0.7, "top_p": 0.95,
            "max_tokens": 1024, "stream": True, "stream_options": {"include_usage": True},
        }.items())

    def test_accepts_a_different_api_address_with_a_trailing_slash(self) -> None:
        events = _reply()

        requests, _ = _run(events, range(45), ["--base-url", "http://localhost:9000/v1/"])

        self.assertEqual(requests[0].full_url, "http://localhost:9000/v1/chat/completions")

    def test_rejects_non_http_addresses(self) -> None:
        events = _reply()

        with self.assertRaisesRegex(ValueError, "HTTP"):
            _run(events, range(45), ["--base-url", "file:///tmp/"])

    def test_rejects_queries_in_the_api_root(self) -> None:
        events = _reply()

        with self.assertRaisesRegex(ValueError, "base URL"):
            _run(events, range(45), ["--base-url", "http://localhost/v1?debug=1"])


class MeasurementTests(unittest.TestCase):
    def test_times_from_first_reasoning_delta_to_last_content_delta(self) -> None:
        events = _reply()

        _, report = _run(events, [1, 2, 5] * 15)

        self.assertIn('"runs"', report)
        first = json.loads(report)["runs"][0]
        self.assertEqual(first["ttft_s"], 1)
        self.assertEqual(first["decode_s"], 3)
        self.assertEqual(first["tok_s"], 341)
        self.assertEqual(first["tok_per_round"], 2)
        self.assertEqual(first["token_sha256"], "ab" * 32)
        self.assertNotIn("hidden", report)
        self.assertNotIn("answer", report)

    def test_weights_throughput_by_decode_time_across_prompts(self) -> None:
        events = _reply()

        _, output = _run(events, [0, 1, 2, 3, 4, 6, 7, 8, 14] * 5)

        self.assertEqual(json.loads(output).get("overall_tok_s"), 341)

    def test_reports_medians_by_prompt(self) -> None:
        events = _reply()

        _, output = _run(events, [0, 1, 2, 3, 4, 6, 7, 8, 14] + list(range(36)))

        self.assertEqual(json.loads(output).get("median_tok_s"), {
            "ru": 511.5, "python": 1023, "reason": 1023, "technical": 1023, "systems": 1023,
        })


class InvalidStreamTests(unittest.TestCase):
    def test_rejects_short_replies(self) -> None:
        events = _reply().replace(b"1024", b"127")

        with self.assertRaisesRegex(ValueError, "completion_tokens"):
            _run(events, range(45))

    def test_rejects_unfinished_replies(self) -> None:
        events = _reply().replace(b'"length"', b'null')

        with self.assertRaisesRegex(ValueError, "finish_reason"):
            _run(events, range(45))

    def test_discards_error_details_from_the_stream(self) -> None:
        events = b'data: {"error":{"message":"private"}}\n' + _reply()

        with self.assertRaisesRegex(RuntimeError, "^ru seed 1400: server reported an error$"):
            _run(events, range(45))

    def test_rejects_invalid_round_counts(self) -> None:
        events = _reply().replace(b'"rounds":512', b'"rounds":-1')

        with self.assertRaisesRegex(ValueError, "rounds"):
            _run(events, range(45))

    def test_prevents_raw_text_in_the_digest_field(self) -> None:
        events = _reply().replace(b"ab" * 32, b"unexpected text")

        with self.assertRaisesRegex(ValueError, "^ru seed 1400: invalid token digest$"):
            _run(events, range(45))

    def test_requires_a_positive_decode_interval(self) -> None:
        events = _reply()

        with self.assertRaisesRegex(ValueError, "decode interval"):
            _run(events, [1, 3, 2] * 15)
