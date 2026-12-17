import json
import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from threading import Barrier, local
from unittest.mock import patch
from urllib.request import OpenerDirector, Request

import mixed


def _reply() -> bytes:
    return (
        b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n'
        b'data: {"choices":[{"delta":{"content":"private"}}]}\n'
        b'data: {"choices":[{"delta":{"content":"answer"}}]}\n'
        b'data: {"usage":{"completion_tokens":256}}\n'
        b'data: [DONE]\n'
    )


def _benchmark(events: bytes) -> tuple[dict[int, Request], str]:
    requests: dict[int, Request] = {}
    output = StringIO()
    clock = local()
    clients = Barrier(16)

    def respond(request: Request, timeout: int) -> BytesIO:
        clients.wait(timeout=5)
        seed = json.loads(request.data)["seed"]
        requests[seed] = request
        start = 1 if seed % 100 == 40 else 2
        duration = {121: 4, 122: 9, 123: 7}[seed // 100]
        clock.readings = iter([start, start + duration])
        return BytesIO(events)

    def now() -> float:
        return next(clock.readings)

    with (
        patch.object(OpenerDirector, "open", side_effect=respond),
        patch("mixed.monotonic", now),
        redirect_stdout(output),
    ):
        mixed.main()
    return requests, output.getvalue()


class MixedTests(unittest.TestCase):
    def test_sends_three_batches_of_sixteen_clients(self) -> None:
        events = _reply()

        requests, _ = _benchmark(events)

        self.assertEqual(sorted(requests), [
            *range(12140, 12156), *range(12240, 12256), *range(12340, 12356),
        ])

    def test_pairs_russian_and_python_prompts_at_the_release_settings(self) -> None:
        events = _reply()

        requests, _ = _benchmark(events)

        self.assertEqual(requests[12140].full_url, "http://127.0.0.1:18888/v1/chat/completions")
        self.assertEqual(requests[12140].get_header("Content-type"), "application/json")
        first = json.loads(requests[12140].data)
        self.assertGreaterEqual(first.items(), {
            "model": "DeepSeek-V4.1-Flash-1214", "temperature": 0.7, "top_p": 0.95,
            "max_tokens": 256, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }.items())
        self.assertIn("истории переработки отходов", first["messages"][0]["content"])
        self.assertIn("Python class for a переработки отходов",
                      json.loads(requests[12141].data)["messages"][0]["content"])
        self.assertIn("Python class for a типографий",
                      json.loads(requests[12355].data)["messages"][0]["content"])

    def test_measures_the_group_window_excluding_each_first_token(self) -> None:
        events = _reply()

        _, output = _benchmark(events)

        self.assertIn('"runs"', output)
        self.assertEqual(json.loads(output)["runs"], [816, 408, 510])
        self.assertNotIn("private", output)
        self.assertNotIn("answer", output)

    def test_reports_the_median_across_three_batches(self) -> None:
        events = _reply()

        _, output = _benchmark(events)

        self.assertEqual(json.loads(output).get("median_aggregate_tok_s"), 510)

    def test_rejects_incomplete_replies(self) -> None:
        events = _reply().replace(b"256", b"127")

        with self.assertRaisesRegex(ValueError, "completion_tokens"):
            _benchmark(events)

    def test_requires_more_than_one_content_delta_per_stream(self) -> None:
        events = _reply().replace(b'{"content":"private"}', b'{"role":"assistant"}')

        with self.assertRaisesRegex(ValueError, "decode interval"):
            _benchmark(events)

    def test_excludes_error_details_from_an_interrupted_stream(self) -> None:
        events = b'data: {"error":{"message":"private"}}\n' + _reply()

        with self.assertRaisesRegex(RuntimeError, "^Client 0: server reported an error$"):
            _benchmark(events)
