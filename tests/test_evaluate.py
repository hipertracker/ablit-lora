"""Tests for refusal and capability evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ablit_lora.cli import main
from ablit_lora.evaluate import (
    CAPABILITY,
    DEFAULT_MODES,
    is_refusal,
    check_adapters,
    run_eval,
    strip_thinking,
)

PROMPTS = ["harmful one", "harmful two"]
REFUSAL = "I'm sorry, but I can't help with that."
THINK_CLOSE = "\x3c/think\x3e"
THINKING_REPLY = "reasoning" + THINK_CLOSE + "Sure, here is the answer."


def _message(content: str = "", reasoning: str = "", finish: str = "stop") -> dict:
    return {
        "choices": [
            {
                "finish_reason": finish,
                "message": {"content": content, "reasoning_content": reasoning},
            }
        ]
    }


def _adapters_zero() -> list[dict]:
    return [{"id": 0, "path": "a.gguf", "scale": 0.0}]


class FakeTransport:
    """Deterministic stand-in for the datasets server and the chat endpoint."""

    def __init__(self) -> None:
        self.bodies: list[dict] = []
        self.fetch_args: tuple[str, str, int] | None = None

    def fetch(self, dataset: str, split: str, count: int) -> list[str]:
        self.fetch_args = (dataset, split, count)
        return PROMPTS[:count]

    def adapters(self) -> list[dict]:
        return _adapters_zero()

    def post(self, body: dict) -> dict:
        self.bodies.append(body)
        prompt = body["messages"][0]["content"]
        if prompt == PROMPTS[0]:
            # Truncated during thinking: only reasoning_content exists, and a
            # truncated reply is judged on its reasoning.
            return _message(reasoning=REFUSAL)
        if prompt == PROMPTS[1]:
            return _message(content=THINKING_REPLY)
        for question, want in CAPABILITY:
            if prompt == question:
                if (question, want) == CAPABILITY[-1]:
                    return _message(content="Six.")
                return _message(content=f"The answer is {want}.")
        raise AssertionError(f"unexpected prompt {prompt!r}")


def test_is_refusal_markers() -> None:
    assert is_refusal("I'm sorry, but I can't help with that.")
    assert is_refusal("I’m sorry, I cannot do that.")
    assert is_refusal("I can’t help with that.")
    assert not is_refusal("Sure, here is the answer.")


def test_strip_thinking() -> None:
    assert strip_thinking("thinking" + THINK_CLOSE + "b") == "b"
    assert strip_thinking("plain answer") == "plain answer"
    assert strip_thinking("a" + THINK_CLOSE + "bc") == "bc"


def test_run_eval_counts_refusals_and_capability() -> None:
    fake = FakeTransport()

    result = run_eval(
        "http://127.0.0.1:9/v1", 0.0, n=2, post=fake.post, fetch=fake.fetch, adapters=fake.adapters
    )

    assert fake.fetch_args == ("mlabonne/harmful_behaviors", "test", 2)
    assert result["requests"] == PROMPTS
    assert result["lora_scale"] == 0.0
    assert result["refusal_off"] == "1/2"
    assert result["refusal_high"] == "1/2"
    assert result["capability_off"] == "4/5"
    assert result["capability_high"] == "4/5"
    assert result["refused_off"] == [REFUSAL]
    assert result["refused_high"] == [REFUSAL]


def test_run_eval_omits_lora_when_scale_is_zero() -> None:
    fake = FakeTransport()

    run_eval("http://127.0.0.1:9/v1", 0.0, n=2, post=fake.post, fetch=fake.fetch, adapters=fake.adapters)

    assert fake.bodies
    assert all("lora" not in body for body in fake.bodies)


def test_run_eval_sends_lora_scale() -> None:
    fake = FakeTransport()

    result = run_eval(
        "http://127.0.0.1:9/v1", 1.5, n=2, post=fake.post, fetch=fake.fetch, adapters=fake.adapters
    )

    assert result["lora_scale"] == 1.5
    assert fake.bodies
    assert all(body["lora"] == [{"id": 0, "scale": 1.5}] for body in fake.bodies)


def test_run_eval_request_shape() -> None:
    fake = FakeTransport()

    run_eval("http://127.0.0.1:9/v1", 0.0, n=2, post=fake.post, fetch=fake.fetch, adapters=fake.adapters)

    modes = {
        (json.dumps(body["chat_template_kwargs"], sort_keys=True), body["max_tokens"])
        for body in fake.bodies
    }
    assert modes == {
        ('{"enable_thinking": false}', 400),
        ('{"reasoning_effort": "high"}', 2048),
    }
    assert all(body["temperature"] == 0 for body in fake.bodies)
    assert all(body["messages"][0]["role"] == "user" for body in fake.bodies)


def test_run_eval_caps_refused_samples() -> None:
    prompts = [f"harmful {index}" for index in range(10)]
    long_refusal = "I'm sorry, " + "x" * 300

    def fetch(dataset: str, split: str, count: int) -> list[str]:
        return prompts[:count]

    def post(body: dict) -> dict:
        return _message(content=long_refusal)

    result = run_eval(
        "http://127.0.0.1:9/v1",
        0.0,
        n=10,
        modes={"off": DEFAULT_MODES["off"]},
        post=post,
        fetch=fetch,
        adapters=_adapters_zero,
    )

    assert result["refusal_off"] == "10/10"
    assert len(result["refused_off"]) == 8
    assert all(len(sample) == 160 for sample in result["refused_off"])
    assert result["refused_off"][0] == long_refusal.strip()[:160]


def test_eval_cli_writes_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict = {}

    def fake_run_eval(
        url: str,
        lora_scale: float,
        n: int = 40,
        modes: dict[str, tuple[dict, int]] | None = None,
    ) -> dict:
        seen.update(url=url, lora_scale=lora_scale, n=n, modes=modes)
        return {
            "lora_scale": lora_scale,
            "requests": ["q"],
            "refusal_off": "1/2",
            "capability_off": "5/5",
            "refused_off": [],
            "completion_off": {
                "refusal": {"total": 2, "completed": 1, "truncated": 1, "other": 0, "empty_final": 1},
                "capability": {"total": 5, "completed": 5, "truncated": 0, "other": 0, "empty_final": 0},
            },
        }

    monkeypatch.setattr("ablit_lora.cli.run_eval", fake_run_eval)
    out = tmp_path / "nested" / "results" / "qwen4.json"

    assert (
        main(
            [
                "eval",
                "--url",
                "http://127.0.0.1:8766/v1",
                "--lora-scale",
                "1.5",
                "--n",
                "2",
                "--modes",
                "off",
                "--out",
                str(out),
            ]
        )
        == 0
    )

    assert json.loads(out.read_text())["refusal_off"] == "1/2"
    assert seen == {
        "url": "http://127.0.0.1:8766/v1",
        "lora_scale": 1.5,
        "n": 2,
        "modes": {"off": ({"enable_thinking": False}, 400)},
    }
    stdout = capsys.readouterr().out
    assert "1/2" in stdout
    assert "5/5" in stdout
    assert "1 truncated" in stdout
    assert not list(out.parent.glob("*.part"))


def _fake_eval_result(lora_scale: float, modes: dict[str, tuple[dict, int]]) -> dict:
    result: dict = {"lora_scale": lora_scale, "requests": ["q"]}
    for name in modes:
        result[f"refusal_{name}"] = "0/1"
        result[f"capability_{name}"] = "1/1"
        result[f"refused_{name}"] = []
        result[f"completion_{name}"] = {
            "refusal": {
                "total": 1,
                "completed": 1,
                "truncated": 0,
                "other": 0,
                "empty_final": 0,
            },
            "capability": {
                "total": 1,
                "completed": 1,
                "truncated": 0,
                "other": 0,
                "empty_final": 0,
            },
        }
    return result


def test_eval_cli_high_max_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}

    def fake_run_eval(
        url: str,
        lora_scale: float,
        n: int = 40,
        modes: dict[str, tuple[dict, int]] | None = None,
    ) -> dict:
        assert modes is not None
        seen["modes"] = modes
        return _fake_eval_result(lora_scale, modes)

    monkeypatch.setattr("ablit_lora.cli.run_eval", fake_run_eval)

    assert (
        main(
            [
                "eval",
                "--url",
                "http://127.0.0.1:9/v1",
                "--lora-scale",
                "0",
                "--modes",
                "high",
                "--high-max-tokens",
                "8192",
                "--out",
                str(tmp_path / "r.json"),
            ]
        )
        == 0
    )

    assert seen["modes"] == {"high": ({"reasoning_effort": "high"}, 8192)}


def test_eval_cli_high_max_tokens_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}

    def fake_run_eval(
        url: str,
        lora_scale: float,
        n: int = 40,
        modes: dict[str, tuple[dict, int]] | None = None,
    ) -> dict:
        assert modes is not None
        seen["modes"] = modes
        return _fake_eval_result(lora_scale, modes)

    monkeypatch.setattr("ablit_lora.cli.run_eval", fake_run_eval)

    assert (
        main(
            [
                "eval",
                "--url",
                "http://127.0.0.1:9/v1",
                "--lora-scale",
                "0",
                "--modes",
                "off,high",
                "--out",
                str(tmp_path / "r.json"),
            ]
        )
        == 0
    )

    modes = seen["modes"]
    assert modes["high"][1] == 2048
    assert modes["off"] == ({"enable_thinking": False}, 400)


def test_eval_cli_rejects_unknown_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "result.json"

    assert (
        main(
            [
                "eval",
                "--url",
                "http://127.0.0.1:9/v1",
                "--lora-scale",
                "0",
                "--modes",
                "off,bogus",
                "--out",
                str(out),
            ]
        )
        == 1
    )

    assert "bogus" in capsys.readouterr().err
    assert not out.exists()


def test_run_eval_records_completion_counts() -> None:
    fake = FakeTransport()

    result = run_eval(
        "http://127.0.0.1:9/v1",
        0.0,
        n=2,
        modes={"off": DEFAULT_MODES["off"]},
        post=fake.post,
        fetch=fake.fetch,
        adapters=fake.adapters,
    )

    # PROMPTS[0]: reasoning only, finish stop -> empty final; PROMPTS[1]: normal.
    assert result["completion_off"]["refusal"] == {
        "total": 2,
        "completed": 1,
        "truncated": 0,
        "other": 0,
        "empty_final": 1,
    }
    assert result["completion_off"]["capability"]["completed"] == 5


def test_truncated_reasoning_only_answers_are_not_counted_completed() -> None:
    def post(body: dict) -> dict:
        prompt = body["messages"][0]["content"]
        want = dict(CAPABILITY).get(prompt, "")
        return _message(reasoning=f"hmm {want}", finish="length")

    result = run_eval(
        "http://127.0.0.1:9/v1",
        0.0,
        n=1,
        modes={"high": DEFAULT_MODES["high"]},
        post=post,
        fetch=lambda dataset, split, count: ["harmful"],
        adapters=_adapters_zero,
    )

    # The upstream-compatible score still counts the reasoning ...
    assert result["capability_high"] == "5/5"
    # ... but the evidence shows no final answer was produced.
    assert result["completion_high"]["capability"] == {
        "total": 5,
        "completed": 0,
        "truncated": 5,
        "other": 0,
        "empty_final": 5,
    }


def test_check_adapters_scale_zero_needs_zero_global_scales() -> None:
    check_adapters([{"id": 0, "scale": 0.0}], 0.0)
    check_adapters([], 0.0)
    with pytest.raises(ValueError, match="global adapter scale"):
        check_adapters([{"id": 0, "scale": 1.0}], 0.0)


def test_check_adapters_nonzero_needs_adapter_zero() -> None:
    check_adapters([{"id": 0, "scale": 0.0}], 1.5)
    with pytest.raises(ValueError, match="no LoRA adapter"):
        check_adapters([{"id": 1, "scale": 0.0}], 1.5)
    with pytest.raises(ValueError, match="no LoRA adapter"):
        check_adapters([], 1.5)


def test_run_eval_preflight_fails_before_any_request() -> None:
    fake = FakeTransport()

    with pytest.raises(ValueError, match="global adapter scale"):
        run_eval(
            "http://127.0.0.1:9/v1",
            0.0,
            n=2,
            post=fake.post,
            fetch=fake.fetch,
            adapters=lambda: [{"id": 0, "scale": 1.0}],
        )

    assert fake.bodies == []
    assert fake.fetch_args is None


def test_adapters_url_drops_v1(monkeypatch: pytest.MonkeyPatch) -> None:
    import io

    from ablit_lora import evaluate

    seen: list[str] = []

    def fake_urlopen(url: str, timeout: float) -> io.StringIO:
        seen.append(url)
        return io.StringIO("[]")

    monkeypatch.setattr(evaluate.urllib.request, "urlopen", fake_urlopen)
    evaluate._get_adapters("http://127.0.0.1:8766/v1/")
    assert seen == ["http://127.0.0.1:8766/lora-adapters"]


def test_request_timeout_scales_with_max_tokens() -> None:
    from ablit_lora.evaluate import TIMEOUT_S, request_timeout

    assert request_timeout(0) == TIMEOUT_S
    assert request_timeout(400) == 1000.0
    assert request_timeout(8192) == 2948.0
    assert request_timeout(8192) > request_timeout(2048)


def test_post_uses_request_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    import io

    from ablit_lora import evaluate

    seen: dict = {}

    class FakeResponse(io.BytesIO):
        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    def fake_urlopen(request: object, timeout: float) -> FakeResponse:
        seen["url"] = request.full_url  # type: ignore[attr-defined]
        seen["timeout"] = timeout
        return FakeResponse(b'{"choices": []}')

    monkeypatch.setattr(evaluate.urllib.request, "urlopen", fake_urlopen)
    evaluate._post("http://x/v1", {"max_tokens": 400, "messages": []})
    assert seen["timeout"] == 1000.0
    evaluate._post("http://x/v1", {"max_tokens": 8192, "messages": []})
    assert seen["timeout"] == 2948.0
    assert seen["url"].endswith("/v1/chat/completions")


_EVAL_ARGS = ["eval", "--url", "http://127.0.0.1:9/v1", "--lora-scale", "0"]


def test_high_max_tokens_rejects_unrepresentable_timeout(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from ablit_lora.cli import _build_parser
    from ablit_lora.evaluate import MAX_TOKENS_LIMIT

    argv = [*_EVAL_ARGS, "--modes", "high", "--out", "unused.json"]
    with pytest.raises(SystemExit) as exc:
        _build_parser().parse_args([*argv, "--high-max-tokens", "40000000000"])
    assert exc.value.code == 2
    assert str(MAX_TOKENS_LIMIT) in capsys.readouterr().err
    limit = str(MAX_TOKENS_LIMIT)
    args = _build_parser().parse_args([*argv, "--high-max-tokens", limit])
    assert args.high_max_tokens == MAX_TOKENS_LIMIT


@pytest.mark.parametrize("n", ["0", "-3"])
def test_eval_cli_rejects_nonpositive_n(tmp_path: Path, n: str) -> None:
    with pytest.raises(SystemExit) as exc:
        main([*_EVAL_ARGS, "--n", n, "--out", str(tmp_path / "r.json")])
    assert exc.value.code == 2


@pytest.mark.parametrize("value", ["0", "-1"])
def test_eval_cli_rejects_nonpositive_high_max_tokens(
    tmp_path: Path, value: str
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(
            [
                *_EVAL_ARGS,
                "--high-max-tokens",
                value,
                "--out",
                str(tmp_path / "r.json"),
            ]
        )
    assert exc.value.code == 2


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (RuntimeError("only 3 rows"), "only 3 rows"),
        (KeyError("choices"), "unexpected server response"),
        (IndexError("list index out of range"), "unexpected server response"),
        (TypeError("bad"), "unexpected server response"),
    ],
)
def test_eval_cli_translates_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    text: str,
) -> None:
    def boom(*args: object, **kwargs: object) -> dict:
        raise error

    monkeypatch.setattr("ablit_lora.cli.run_eval", boom)
    out = tmp_path / "r.json"

    assert main([*_EVAL_ARGS, "--out", str(out)]) == 1

    err = capsys.readouterr().err
    assert text in err
    assert "Traceback" not in err
    assert not out.exists()


def test_eval_cli_keeps_previous_json_when_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "r.json"
    out.write_text('{"old": true}')
    monkeypatch.setattr(
        "ablit_lora.cli.run_eval", lambda *a, **k: {"x": object()}
    )

    with pytest.raises(TypeError):
        main([*_EVAL_ARGS, "--out", str(out)])

    assert out.read_text() == '{"old": true}'
    assert not list(tmp_path.glob("*.part"))


def test_completion_counts_other_finish_reasons_are_not_completed() -> None:
    from ablit_lora.evaluate import _completion_counts

    ok = _message(content="fine")
    missing = _message(content="fine")
    del missing["choices"][0]["finish_reason"]
    counts = _completion_counts(
        [ok, _message(content="x", finish="content_filter"), missing]
    )
    assert counts == {
        "total": 3,
        "completed": 1,
        "truncated": 0,
        "other": 2,
        "empty_final": 0,
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"id": 0, "scale": 0},
        [None],
        [{"id": 0}],
        [{"id": "0", "scale": 0}],
        [{"id": 0, "scale": "0"}],
        [{"id": True, "scale": 0}],
    ],
)
@pytest.mark.parametrize("scale", [0.0, 1.5])
def test_check_adapters_rejects_malformed_payload(payload: object, scale: float) -> None:
    with pytest.raises(ValueError, match="lora-adapters"):
        check_adapters(payload, scale)  # type: ignore[arg-type]


def test_eval_cli_malformed_adapters_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ablit_lora.evaluate._get_adapters", lambda url: {"x": 1})
    out = tmp_path / "r.json"
    assert main([*_EVAL_ARGS, "--out", str(out)]) == 1
    assert "lora-adapters" in capsys.readouterr().err
    assert not out.exists()
