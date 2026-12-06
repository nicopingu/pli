"""PLI (24/11/2026): a pasted Hugging Face link names its model (taken from Rapid-MLX 1.0.2)."""

from __future__ import annotations

import pytest

from pli import hub
from pli.cli import main


@pytest.mark.parametrize("link, repo", [
    ("https://huggingface.co/mlx-community/Qwen3.8-27B-4bit", "mlx-community/Qwen3.8-27B-4bit"),
    ("https://huggingface.co/mlx-community/Qwen3.8-27B-4bit/", "mlx-community/Qwen3.8-27B-4bit"),
    ("http://www.huggingface.co/z-lab/Qwen3.8-27B-DFlash2", "z-lab/Qwen3.8-27B-DFlash2"),
    ("https://hf.co/sabicap/sabi-noema", "sabicap/sabi-noema"),
    ("https://hf-mirror.com/sabicap/sabi-noema", "sabicap/sabi-noema"),
    ("https://huggingface.co/nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft#NVIDIA", "nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft"),
    ("https://huggingface.co/owner/name?library=mlx", "owner/name"),
    ("https://huggingface.co/owner/name/tree/main", "owner/name"),
    ("https://huggingface.co/owner/name/blob/main/config.json", "owner/name"),
    ("https://huggingface.co/owner/name/resolve/main/README.md", "owner/name"),
    ("  https://huggingface.co/owner/name  ", "owner/name"),
])
def test_model_links_give_their_repo_id(link, repo):
    assert hub.repo_from_link(link) == repo


@pytest.mark.parametrize("text", ["owner/name", "/Users/c3po/modeles/x", "--port", "8080", "https://github.com/a/b",
                                  "huggingface.co/owner/name"])
def test_anything_else_is_left_alone(text):
    assert hub.repo_from_link(text) is None
    assert hub.links_to_repos(["serve", text]) == ["serve", text]


@pytest.mark.parametrize("link, said", [
    ("https://huggingface.co/datasets/owner/data", "not a Hugging Face model page"),
    ("https://huggingface.co/spaces/owner/app", "not a Hugging Face model page"),
    ("https://huggingface.co/models?search=qwen", "not a Hugging Face model page"),
    ("https://huggingface.co/owner", "not a Hugging Face model page"),
    ("https://huggingface.co/owner/name/tree/v2", "main branch"),
    ("https://huggingface.co/owner/name/discussions/3", "main branch"),
    # Olala keeps each quantization in a subfolder: refused with the reason, nothing downloaded
    ("https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-MLX/tree/main/q8", "subfolder q8"),
    ("https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-MLX/blob/main/q8/config.json", "subfolder q8"),
])
def test_links_pli_cannot_serve_are_refused_with_the_reason(link, said):
    with pytest.raises(ValueError, match=said):
        hub.repo_from_link(link)


def test_the_command_line_reads_a_link_as_its_repo(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr("pli.cli.cmd_info", lambda args: seen.append(args.model) or 0)
    from pli import cli

    parser = cli.build_parser()
    monkeypatch.setattr(cli, "build_parser", lambda: parser)
    for action in parser._subparsers._group_actions[0].choices.values():
        if action.prog.endswith(" info"):
            action.set_defaults(func=lambda args: seen.append(args.model) or 0)
    assert main(["info", "https://huggingface.co/sabicap/sabi-noema#card"]) == 0
    assert seen == ["sabicap/sabi-noema"]
    assert "read as sabicap/sabi-noema" in capsys.readouterr().err


def test_the_command_line_refuses_a_subfolder_link(capsys):
    assert main(["pull", "https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-MLX/tree/main/q8"]) == 1
    assert "subfolder q8" in capsys.readouterr().err
