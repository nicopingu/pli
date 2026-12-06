"""PLI 7.6.15: the image child, started with -I from a venv without PLI, still imports pli.gen."""

import os
import subprocess
import sys

FILS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "pli", "gen", "child_image.py"))


def test_image_child_finds_pli_without_install(tmp_path):
    code = ("import runpy, sys; sys.argv = ['child_image.py']; runpy.run_path(%r, run_name='essai'); "
            "import pli.gen.h3image_lora as m; print(m.__file__)") % FILS
    # -I -S: no site-packages at all, so only the path the child adds can find pli
    p = subprocess.run([sys.executable, "-I", "-S", "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr[-500:]
    assert p.stdout.strip().endswith("h3image_lora.py")
