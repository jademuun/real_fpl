"""Gemini helpers and the archive-before-parse / key-never-leaks guarantees.

No network and no real key: the HTTP session is mocked and the key is a fake.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from real_fpl import llm
from real_fpl.http import Fetcher
from real_fpl.transform import llm as t

FIX = Path(__file__).parent / "fixtures"
FAKE_KEY = "AIzaFAKE-not-a-real-key-0000000000000"


def load(name: str) -> dict:
    return json.loads((FIX / name).read_text())


def test_payload_has_prompt_and_schema() -> None:
    p = t.build_payload("hello", t.PICK_SCHEMA)
    assert p["contents"][0]["parts"][0]["text"] == "hello"
    cfg = p["generationConfig"]
    assert cfg["responseMimeType"] == "application/json"
    assert cfg["responseSchema"] == t.PICK_SCHEMA
    assert "generationConfig" not in t.build_payload("hello")


def test_text_and_usage_from_sample() -> None:
    reply = load("gemini_generate_content.json")
    assert t.extract_text(reply).startswith("Fantasy Premier League")
    assert t.extract_usage(reply) == {
        "promptTokenCount": 10, "candidatesTokenCount": 46, "totalTokenCount": 56,
    }


def test_no_candidates_is_rejected() -> None:
    with pytest.raises(t.BadReply):
        t.extract_text({"promptFeedback": {"blockReason": "SAFETY"}})


def test_valid_pick_accepted() -> None:
    text = t.extract_text(load("gemini_generate_content_json.json"))
    out = t.validate_pick(text, {"p517052", "p1"})
    assert out["pick"] == "p517052" and out["reason"]


def test_pick_outside_shortlist_rejected() -> None:
    text = t.extract_text(load("gemini_generate_content_json.json"))
    with pytest.raises(t.BadReply):
        t.validate_pick(text, {"p1", "p2"})


@pytest.mark.parametrize("text", ["Sure! Buy Haaland.", "[1, 2]", '{"pick": "p1"}', '{"pick": 1, "reason": "x"}'])
def test_non_json_or_wrong_shape_rejected(text: str) -> None:
    with pytest.raises(t.BadReply):
        t.validate_pick(text, {"p1"})


def _fetcher(tmp_path: Path, status: int, body: bytes) -> Fetcher:
    f = Fetcher("llm", 0, headers={"x-goog-api-key": FAKE_KEY}, raw_dir=tmp_path)
    resp = requests.Response()
    resp.status_code = status
    resp._content = body
    resp.url = "https://example.test/models/m:generateContent"
    f.session = MagicMock()
    f.session.request.return_value = resp
    return f


def _archived(tmp_path: Path, label: str) -> list[bytes]:
    return [gzip.open(p).read() for p in (tmp_path / "llm" / label).glob("*.json.gz")]


def test_post_json_archives_request_and_reply(tmp_path: Path) -> None:
    body = (FIX / "gemini_generate_content.json").read_bytes()
    f = _fetcher(tmp_path, 200, body)
    out = f.post_json("https://example.test/x", {"a": 1}, label="generate-content")
    assert out == json.loads(body)
    assert _archived(tmp_path, "generate-content") == [body]
    assert json.loads(_archived(tmp_path, "generate-content-request")[0]) == {"a": 1}
    assert f.conn is None  # no raw_fetches row


def test_reply_is_archived_before_it_is_parsed(tmp_path: Path) -> None:
    f = _fetcher(tmp_path, 200, b"<html>not json</html>")
    with pytest.raises(json.JSONDecodeError):
        f.post_json("https://example.test/x", {}, label="generate-content")
    assert _archived(tmp_path, "generate-content") == [b"<html>not json</html>"]


def test_key_never_leaks(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    ok = _fetcher(tmp_path, 200, (FIX / "gemini_generate_content.json").read_bytes())
    llm.generate("hi", fetcher=ok)

    err = json.dumps({"error": {"code": 400, "message": "API key not valid. Please pass a valid API key."}})
    bad = _fetcher(tmp_path, 400, err.encode())
    with pytest.raises(llm.LLMError) as exc:
        llm.generate("hi", schema=t.PICK_SCHEMA, fetcher=bad)
    assert "400" in str(exc.value) and "API key not valid" in str(exc.value)

    # ...but nowhere else.
    texts = [str(exc.value), repr(exc.value), repr(ok), repr(bad)]
    for label in ("generate-content", "generate-content-request"):
        texts += [b.decode() for b in _archived(tmp_path, label)]
    out = capsys.readouterr()
    texts += [out.out, out.err]
    assert not any(FAKE_KEY in x for x in texts)
    # The call passed no key in the URL either.
    for f in (ok, bad):
        assert "key=" not in f.session.request.call_args.args[1]


def test_missing_key_gives_hint(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(llm.LLMError, match="aistudio.google.com"):
        llm.make_fetcher()


def test_429_exhausted_is_a_clean_error(tmp_path: Path, monkeypatch, capsys) -> None:
    from typer.testing import CliRunner

    from real_fpl.cli import app

    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    # Skip tenacity's backoff sleep so five attempts take no time.
    monkeypatch.setattr(Fetcher._request.retry, "sleep", lambda s: None)
    bad = _fetcher(tmp_path, 429, b'{"error": {"message": "quota"}}')
    with pytest.raises(llm.LLMError, match="rate limit") as exc:
        llm.generate("hi", fetcher=bad)
    assert bad.session.request.call_count == 5
    assert FAKE_KEY not in str(exc.value)

    # Through the CLI: exit 1, one-line message, no traceback.
    monkeypatch.setattr(llm, "make_fetcher", lambda: _fetcher(tmp_path, 429, b"{}"))
    res = CliRunner().invoke(app, ["ask-llm", "hi"])
    assert res.exit_code == 1
    assert "rate limit" in res.output and FAKE_KEY not in res.output
    assert "Traceback" not in res.output
