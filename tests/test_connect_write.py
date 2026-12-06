"""PLI 7.8.0: pli connect TOOL --write merges PLI into Qwen Code's and Claude Code's settings files."""

import json

import pytest

from pli.install import tools


def test_qwen_code_entry_is_merged_and_a_copy_kept(tmp_path):
    f = tmp_path / "settings.json"
    f.write_text(json.dumps({"theme": "dark", "modelProviders": {"openai": [{"id": "pli", "baseUrl": "http://old/v1"}, {"id": "other"}]}}))
    tools.write_config("qwen-code", "http://mac:8080", "pli", "PLI_API_KEY", "k1", path=str(f))
    d = json.loads(f.read_text())
    assert d["theme"] == "dark" and d["env"]["PLI_API_KEY"] == "k1"
    ids = [e["id"] for e in d["modelProviders"]["openai"]]
    assert ids == ["other", "pli"] and d["modelProviders"]["openai"][-1]["baseUrl"] == "http://mac:8080/v1"
    assert json.loads((tmp_path / "settings.json.before-pli").read_text())["modelProviders"]["openai"][0]["baseUrl"] == "http://old/v1"


def test_claude_code_env_block_without_a_key(tmp_path):
    f = tmp_path / "s.json"
    tools.write_config("claude-code", "http://mac:8080", "qwen4", "PLI_API_KEY", None, path=str(f))
    d = json.loads(f.read_text())
    assert d["env"] == {"ANTHROPIC_BASE_URL": "http://mac:8080", "ANTHROPIC_MODEL": "qwen4"}
    assert not (tmp_path / "s.json.before-pli").exists()


def test_tools_not_checked_are_printed_only(tmp_path):
    with pytest.raises(ValueError):
        tools.write_config("hermes", "http://m:8080", "pli", "K", None, path=str(tmp_path / "x"))
