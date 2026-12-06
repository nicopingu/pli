"""PLI 6: `pli path`, the pli command in a folder of the PATH, and its removal (install/path.py)."""

from __future__ import annotations

import os

import pytest

from pli.install import path


@pytest.fixture
def places(tmp_path):
    target = tmp_path / "venv/bin/pli"
    target.parent.mkdir(parents=True)
    target.write_text("#!/bin/sh\n")
    a, b = tmp_path / "homebrew/bin", tmp_path / "home/.local/bin"
    a.mkdir(parents=True)
    return target, a, b, tmp_path / "home/.zprofile"


def test_link_in_a_path_folder(places):
    target, a, b, z = places
    link, done = path.add({"PATH": f"/usr/bin:{a}"}, z, [a, b], target)
    assert link == a / "pli" and os.readlink(link) == str(target) and not z.exists()
    assert path.add({"PATH": f"{a}"}, z, [a, b], target)[1] == "already there"
    assert path.remove(z, [a, b], target) == [str(a / "pli")] and not (a / "pli").exists()


def test_otherwise_local_bin_and_a_marked_line(places):
    target, a, b, z = places
    z.parent.mkdir(parents=True, exist_ok=True)
    z.write_text("export A=1\n")
    link, done = path.add({"PATH": "/usr/bin"}, z, [a, b], target)
    assert link == b / "pli" and path.MARQUE in z.read_text() and z.read_text().startswith("export A=1\n")
    path.add({"PATH": "/usr/bin"}, z, [a, b], target)
    assert z.read_text().count(path.MARQUE) == 1                 # never twice
    path.remove(z, [a, b], target)
    assert z.read_text() == "export A=1\n" and not link.exists()


def test_does_not_touch_another_pli(places, tmp_path):
    target, a, b, z = places
    (a / "pli").write_text("autre programme")
    with pytest.raises(ValueError, match="not a link"):
        path.add({"PATH": f"{a}"}, z, [a, b], target)
    (a / "pli").unlink()
    (a / "pli").symlink_to(tmp_path / "ailleurs")
    with pytest.raises(ValueError, match="not a PLI installation"):
        path.add({"PATH": f"{a}"}, z, [a, b], target)
    assert path.remove(z, [a, b], target) == [] and (a / "pli").is_symlink()   # not ours: kept
