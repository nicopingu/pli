"""PLI 7.6.15 (Nicolas 02/12/2026): speed of the image, video and audio models in metrics.gen."""

import wave

from pli.gen.child_audio import wav_duration
from pli.webui.inference import view


def _ev(t, a, req, **k):
    return {"t": t, "a": a, "req": req, **k}


def test_gen_image_and_voice_measurements():
    evs = [
        _ev(1.0, "gen_arrival", "g1", family="image", task="image", requested_model="zimage"),
        _ev(2.0, "gen_load_end", "g1", family="image", task="image", duration=30.0),
        _ev(90.0, "gen_done", "g1", family="image", task="image", real_model="zimage", duration=81.0, width=1024,
            hauteur=1024, steps=9),
        _ev(100.0, "gen_arrival", "v1", family="audio", task="synthese"),
        _ev(102.0, "gen_done", "v1", family="audio", task="synthese", real_model="kokoro", duration=2.0, audio_s=6.0),
    ]
    g = view(evs, 110.0)["metrics"]["gen"]
    assert g["image"]["n"] == 1 and g["image"]["total_s"] == 81.0 and g["image"]["s_per_step"] == 9.0
    assert g["image"]["load_s"] == 30.0 and g["image"]["width"] == 1024 and g["image"]["model"] == "zimage"
    assert g["voice"]["speed"] == 3.0 and g["voice"]["media_s"] == 6.0
    assert "listen" not in g


def test_failure_ignored():
    evs = [_ev(1.0, "gen_arrival", "g1", family="image", task="image"),
           _ev(5.0, "gen_failed", "g1", family="image", task="image", duration=4.0)]
    assert view(evs, 10.0)["metrics"]["gen"] == {}


def test_wav_duration(tmp_path):
    f = tmp_path / "a.wav"
    with wave.open(str(f), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\0\0" * 24000)
    assert wav_duration(str(f)) == 1.5
    g = tmp_path / "b.mp3"; g.write_bytes(b"ID3xxxx")
    assert wav_duration(str(g)) is None
