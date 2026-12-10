"""Cache robustness and named LLM references (D23). No network."""

import json

import httpx
import pytest

from evals.judge import compare_labels
from evals.judge.gemini import JudgeCache
from evals.judge.judge import PROMPT_DIGEST
from evals.judge.openrouter import OpenRouterClient


def test_a_broken_cache_line_is_skipped_and_counted_not_fatal(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text('{"key": "a", "value": {"ok": true}}\n{"key": "b", "val{"key": "c"\n{"key": "d", "value": {"ok": false}}\n', encoding="utf-8")
    cache = JudgeCache(path)
    assert cache.get("a") == {"ok": True} and cache.get("d") == {"ok": False} and cache.skipped == 1


def test_the_cache_row_records_which_host_served_the_reply(tmp_path):
    reply = {"provider": "HostA", "choices": [{"message": {"content": '{"ok": true}'}}], "usage": {"cost": 0.0}}
    http = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=reply)))
    client = OpenRouterClient("k", "x/y:free", http=http, cache=JudgeCache(tmp_path / "c.jsonl"), min_interval=0)
    client.generate_json("q", {"type": "OBJECT", "properties": {"ok": {"type": "BOOLEAN"}}, "required": ["ok"]})
    row = json.loads((tmp_path / "c.jsonl").read_text(encoding="utf-8"))
    assert row["provider"] == "HostA" and row["value"] == {"ok": True}


def _labels_file(path, digest):
    row = {"id": "a", "labels": {"faithful": True, "correct": False, "citations_ok": True},
           "raw": {"unsupported_claims": [], "correctness_problems": [], "citation_problems": []}}
    path.write_text(json.dumps({"meta": {"prompt_digest": digest}, "verdicts": [row]}), encoding="utf-8")


def test_a_named_reference_loads_its_files_and_refuses_another_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(compare_labels, "V0", tmp_path)
    for split in ("dev", "test"):
        _labels_file(tmp_path / f"labels-v2-deepseek-v4.1-flash-{split}.json", PROMPT_DIGEST)
    labels, _, _ = compare_labels.llm_labels("deepseek")
    assert labels["a"]["correct"] is False
    _labels_file(tmp_path / "labels-v2-deepseek-v4.1-flash-test.json", "0" * 64)
    with pytest.raises(ValueError, match="different prompt"):
        compare_labels.llm_labels("deepseek")
