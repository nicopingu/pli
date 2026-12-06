"""PLI 5.8.9: the image child does not inherit the 27B's MLX command buffer sizes (family key « env_removed »)."""

from __future__ import annotations

import sys

import pytest

from pli.gen import config, supervisor
from pli.gen.supervisor import GB, Family, Supervisor


def test_default_list_and_config_key():
    assert supervisor.env_removed(Family(name="image", argv=["x"], port=1)) == ("MLX_MAX_OPS_PER_BUFFER",
                                                                                "MLX_MAX_MB_PER_BUFFER")
    assert supervisor.env_removed(Family(name="audio", argv=["x"], port=1)) == ()
    f = config.families_from({"families": {"image": {"argv": ["x"], "port": 1, "env_retire": []},
                                             "video": {"argv": ["x"], "port": 2, "env_retire": ["MLX_A"]}}})
    assert supervisor.env_removed(f["image"]) == () and supervisor.env_removed(f["video"]) == ("MLX_A",)
    with pytest.raises(ValueError):
        config.families_from({"families": {"image": {"argv": ["x"], "port": 1, "env_retire": "MLX_A"}}})


def test_image_child_does_not_get_variables(monkeypatch, tmp_path):
    vus = {}

    class FauxProc:
        pid = 12345

        def poll(self):
            return None

    def popen(argv, env=None, **kw):
        vus[argv[-1]] = env
        return FauxProc()

    monkeypatch.setenv("MLX_MAX_OPS_PER_BUFFER", "100")
    monkeypatch.setenv("MLX_MAX_MB_PER_BUFFER", "500")
    monkeypatch.setattr(supervisor.subprocess, "Popen", popen)
    fams = {n: Family(name=n, argv=[sys.executable, "-c", "pass", n], port=1, health_delay_s=0.1,
                    health=lambda f: True) for n in ("image", "audio")}
    sup = Supervisor(fams, available_memory=lambda: 64 * GB, swap_bytes=lambda: 0, reserve_bytes=0)
    monkeypatch.setattr(sup, "_write_pid", lambda *a, **k: None)
    for n in fams:
        try:
            sup._start_child(fams[n], sup._states[n])
        except Exception:  # noqa: BLE001 - only the environment given to Popen matters here
            pass
    assert "MLX_MAX_OPS_PER_BUFFER" not in vus["image"] and "MLX_MAX_MB_PER_BUFFER" not in vus["image"]
    assert vus["image"]["PLI_GEN_DRAPEAU"]
    assert vus["audio"]["MLX_MAX_OPS_PER_BUFFER"] == "100"            # other families keep the 27B's environment
