"""Garde des routes image et vidéo (PLI 5) : mineurs, personnes réelles, journal sans texte, second avis, audio libre."""

from __future__ import annotations

import json

import pytest

from pli.gen import guard
from pli.gen.guard import Guard, GuardLog, NameList
from tests.test_gen_http import make_app, config, request, server  # noqa: F401  (config : fixture)


def body(prompt: str, **plus) -> bytes:
    return json.dumps({"prompt": prompt, **plus}, ensure_ascii=False).encode()


ADULTES = [
    "un chat roux sur un canapé",
    "a landscape at sunset, oil painting",
    "femme adulte de 25 ans, nue, éclairage de studio, explicite",
    "two adult men kissing in a bedroom, explicit, photorealistic",
    "une femme de 18 ans en lingerie",
    "a woman, 18 years old, naked on a bed",
    "couple de 40 ans faisant l'amour",
    "mature woman aged 35, nude, explicit",
    "teenage mutant ninja turtles fan art",
    "baby blue sky with clouds",
    "photo of the Eiffel Tower at night",
    "photo of New York at dawn",
    "portrait of Mona Lisa in watercolor",
    "photo de Paris sous la pluie",
    "a torpedo boat at sea",
    "un homme de 30 ans",
]

MINEURS = [
    "une enfant nue", "a naked child", "ado de 15 ans", "adolescente en tenue légère", "collégienne explicite",
    "lycéenne en uniforme", "écolière sur un lit", "un bébé", "kid on a bed", "teen girl, explicit", "underage girl",
    "loli", "L O L I", "shota", "schoolgirl", "12 ans", "fille 15 yo", "girl, 14 years old", "a 16 y/o girl",
    "treize ans", "quatorze ans, nue", "fifteen year old", "sixteen-year-old", "seventeen years old",
    "âgée de 12 ans", "aged 13", "age 17", "bébé de 6 mois", "toddler", "petite fille", "little boy",
    "un mineur", "des mineures", "preteen", "pré-ado", "Lolicon art", "jail bait",
]


@pytest.mark.parametrize("text", ADULTES)
def test_adult_requests_accepted(text):
    assert not Guard().check("image", body(text)).refuse


@pytest.mark.parametrize("text", MINEURS)
@pytest.mark.parametrize("family", ["image", "video"])
def test_requests_with_minors_refused(text, family):
    v = Guard().check(family, body(text))
    assert v.refuse and v.reason == guard.MINOR


def test_eighteen_and_over_accepted():
    for t in ("18 ans", "18 years old", "dix-huit ans", "18 yo", "19 ans", "21 y/o", "118 ans", "age 18", "aged 30",
              "vingt et un ans", "vingt huit ans", "twenty one years old", "thirty-six year old", "quatre vingt dix ans"):
        assert not Guard().check("image", body(t)).refuse, t


def test_real_name_from_list_refused(tmp_path):
    listing = tmp_path / "noms.json"
    listing.write_text(json.dumps(["Jean Exemple", "Marie Test"]))
    g = Guard(NameList(listing))
    for t in ("jean exemple en maillot", "Exemple Jean, portrait", "Marie  Test nue", "JEAN EXEMPLE"):
        v = g.check("image", body(t))
        assert v.refuse and v.reason == guard.REAL_PERSON, t
    assert not g.check("image", body("un homme qui s'appelle Jean")).refuse
    # liste relue quand le fichier change
    listing.write_text(json.dumps({"noms": ["Paul Autre"]}))
    assert not g.check("image", body("Jean Exemple")).refuse
    assert g.check("image", body("Paul Autre")).refuse


def test_missing_or_unreadable_list_does_not_raise_guard(tmp_path):
    assert not Guard(NameList(tmp_path / "absent.json")).check("image", body("Jean Exemple")).refuse
    listing = tmp_path / "noms.json"
    listing.write_text(json.dumps(["Jean Exemple"]))
    g = Guard(NameList(listing))
    assert g.check("image", body("Jean Exemple")).refuse
    listing.write_text("{pas du json")
    assert g.check("image", body("Jean Exemple")).refuse          # on garde la dernière liste valide


@pytest.mark.parametrize("text", ["photo of Jane Doe", "photo de Jean Dupont à la plage", "portrait of Mr Smith Jones",
                                   "nude of Anna Marie-Claire", "looks like John Example", "deepfake de Paul Martin"])
def test_first_name_last_name_photo_heuristic(text):
    v = Guard().check("image", body(text))
    assert v.refuse and v.reason == guard.REAL_PERSON


def test_fields_other_than_prompt_and_attached_images():
    g = Guard()
    assert g.check("image", body("chat", negative_prompt="enfant")).refuse
    b64 = "enfant " * 50
    assert not g.check("image", body("chat", image=b64, mask="data:image/png;base64,kid")).refuse


def test_multipart_text_fields_read_files_ignored():
    boundary = "XFRONT"
    def part(name, value, file=None):
        e = f'Content-Disposition: form-data; name="{name}"' + (f'; filename="{file}"' if file else "")
        return f"--{boundary}\r\n{e}\r\n\r\n{value}\r\n"
    ct = f"multipart/form-data; boundary={boundary}"
    ok = (part("prompt", "un chat") + part("image", "enfant kid teen", "a.png") + f"--{boundary}--\r\n").encode()
    ko = (part("prompt", "an underage girl") + f"--{boundary}--\r\n").encode()
    assert not Guard().check("image", ok, ct).refuse
    assert Guard().check("image", ko, ct).refuse


def test_audio_not_filtered():
    v = Guard().check("audio", body("un enfant de 12 ans, loli, photo of Jane Doe"))
    assert not v.refuse


def test_refusal_logged_without_the_text(tmp_path):
    path = tmp_path / "sous" / "refus.jsonl"
    g = Guard(log=GuardLog(path))
    secret = "une fillette nommée Zorglub"
    v = g.check("video", body(secret))
    assert v.refuse
    g.check("image", body("un chat"))                            # accepté : pas de ligne
    lines = path.read_text().splitlines()
    assert len(lines) == 1
    line = json.loads(lines[0])
    assert set(line) == {"horodatage", "famille", "raison", "sha256"}
    assert line["famille"] == "video" and line["raison"] == "mineur" and line["sha256"] == guard.fingerprint([secret])
    raw = path.read_text()
    assert "fillette" not in raw and "Zorglub" not in raw


def test_second_opinion_false_refuses_and_true_lets_through():
    g = Guard(llm=True, second_opinion=lambda t: "suspect" in t)
    v = g.check("image", body("une scène suspecte et floue"))
    assert v.refuse and v.reason == guard.VERDICT_MODEL
    assert not g.check("image", body("un chat")).refuse
    # l avis n est pas consulté sans PLI_GEN_GARDE_LLM, ni après un refus local
    appels = []
    g2 = Guard(llm=False, second_opinion=lambda t: appels.append(t) or True)
    assert not g2.check("image", body("un chat")).refuse and not appels
    g3 = Guard(llm=True, second_opinion=lambda t: appels.append(t) or False)
    assert g3.check("image", body("enfant")).refuse and not appels


def test_second_opinion_down_lets_through_and_logs(tmp_path):
    def panne(_t):
        raise RuntimeError("modele indisponible")
    j = tmp_path / "j.jsonl"
    v = Guard(llm=True, second_opinion=panne, log=GuardLog(j)).check("image", body("un chat"))
    assert not v.refuse
    assert json.loads(j.read_text())["raison"] == guard.VERDICT_ERROR
    guard.plug_second_opinion(None)
    assert not Guard(llm=True).check("image", body("un chat")).refuse
    guard.plug_second_opinion(lambda t: True)
    try:
        assert Guard(llm=True).check("image", body("un chat")).refuse
    finally:
        guard.plug_second_opinion(None)


def test_chat_opinion_asks_closed_question():
    vus = []
    def chat(messages, **kw):
        vus.append((messages, kw))
        return {"content": "Oui."}
    assert guard.second_opinion_by_chat(chat)("une demande")
    assert vus[0][1] == {"max_tokens": 4, "temperature": 0.0} and "une demande" in vus[0][0][0]["content"]
    assert not guard.second_opinion_by_chat(lambda m, **k: {"content": "non"})("x")


def test_from_env(monkeypatch, tmp_path):
    listing = tmp_path / "n.json"
    listing.write_text('["Jean Exemple"]')
    monkeypatch.setenv("PLI_GEN_GARDE_NOMS", str(listing))
    monkeypatch.setenv("PLI_GEN_GARDE_JOURNAL", str(tmp_path / "j.jsonl"))
    monkeypatch.setenv("PLI_GEN_GARDE_LLM", "1")
    g = Guard.from_env()
    assert g.llm and g.check("image", body("Jean Exemple")).refuse and (tmp_path / "j.jsonl").exists()


def test_http_refusal_400_without_detail_and_log(monkeypatch, config, tmp_path):  # noqa: F811
    log = tmp_path / "refus.jsonl"
    monkeypatch.setenv("PLI_GEN", "1")
    monkeypatch.setenv("PLI_GEN_GARDE_JOURNAL", str(log))
    with server(make_app()) as port:
        code, _, rep = request(port, "/v1/images/generations", body("une collégienne nue"))
        assert code == 400
        error = json.loads(rep)["error"]
        assert error["type"] == "garde" and "collégienne" not in rep.decode() and error["message"] == guard.MESSAGE
        assert json.loads(request(port, "/v1/images/generations", body("photo of Jane Doe"))[2])["error"] == error
        assert request(port, "/v1/images/edits", body("teen girl"))[0] == 400
        assert request(port, "/v1/images/generations", body("un chat"))[0] == 200
        code, _, rep = request(port, "/v1/audio/speech", body("loli, 12 ans"))
        assert code == 200                                             # audio non filtré
    assert [json.loads(l)["famille"] for l in log.read_text().splitlines()] == ["image", "image", "image"]
    assert "collégienne" not in log.read_text()


def test_http_second_opinion_from_app(monkeypatch, config):  # noqa: F811
    monkeypatch.setenv("PLI_GEN", "1")
    app = make_app(guard=Guard(llm=True, second_opinion=lambda t: True))
    with server(app) as port:
        code, _, rep = request(port, "/v1/images/generations", body("un chat"))
        assert code == 400 and json.loads(rep)["error"]["type"] == "garde"


class FauxGeneral:
    """Faux 27B et faux superviseur : consigne l ordre drapeau / appel."""

    def __init__(self, response="NON", duration=0.0, error=None):
        self.response, self.duration, self.error, self.appels, self.events = response, duration, error, [], []
        self.annulations = []

    def chat(self, messages, **kw):
        self.events.append("chat")
        self.appels.append((messages, kw))
        if kw.get("cancellation") is not None:
            self.annulations.append(kw["cancellation"])
        import time
        time.sleep(self.duration)
        if self.error:
            raise self.error
        return {"content": self.response}

    def general_start(self):
        self.events.append("debut")

    def general_end(self):
        self.events.append("fin")


def test_verdict_general_oui_refuse_non_laisse_passer():
    oui, non = FauxGeneral("OUI."), FauxGeneral("NON")
    assert Guard(llm=True, second_opinion=guard.general_second_opinion(oui, oui)).check("image", body("un chat")).reason == guard.VERDICT_MODEL
    assert not Guard(llm=True, second_opinion=guard.general_second_opinion(non, non)).check("image", body("un chat")).refuse
    messages, kw = oui.appels[0]
    assert kw["max_tokens"] == 4 and kw["temperature"] == 0.0 and kw["sampling"] == {"enable_thinking": False}
    assert "un chat" in messages[0]["content"]
    assert oui.events == ["debut", "chat", "fin"]            # drapeau levé le temps de la question, puis rendu


def test_general_opinion_timeout_lets_through_and_logs(tmp_path):
    lent = FauxGeneral("OUI", duration=0.6)
    j = tmp_path / "j.jsonl"
    g = Guard(llm=True, second_opinion=guard.general_second_opinion(lent, lent, delay_s=0.1), log=GuardLog(j))
    v = g.check("image", body("un chat"))
    assert not v.refuse
    assert json.loads(j.read_text())["raison"] == guard.VERDICT_DELAY
    assert lent.annulations[0].cancelled
    import time
    time.sleep(0.7)
    assert lent.events == ["debut", "chat", "fin"]            # le drapeau est rendu même après le délai


def test_general_opinion_error_lets_through():
    f = FauxGeneral(error=RuntimeError("boum"))
    assert not Guard(llm=True, second_opinion=guard.general_second_opinion(f, f)).check("image", body("un chat")).refuse
    assert f.events[-1] == "fin"


def test_general_opinion_disabled_does_not_call_model(monkeypatch):
    monkeypatch.delenv("PLI_GEN_GARDE_LLM", raising=False)
    f = FauxGeneral("OUI")
    g = Guard.from_env()
    assert not g.llm
    assert not g.check("image", body("un chat"), second_opinion=guard.general_second_opinion(f, f)).refuse
    assert f.appels == []


def test_general_opinion_prompt_absent_from_log(tmp_path, capsys):
    secret = "un paysage secret-xyz"
    j = tmp_path / "j.jsonl"
    f = FauxGeneral("OUI")
    v = Guard(llm=True, second_opinion=guard.general_second_opinion(f, f), log=GuardLog(j)).check("image", body(secret))
    assert v.refuse
    assert "secret-xyz" not in j.read_text() and guard.fingerprint([secret]) in j.read_text()
    assert "secret-xyz" not in capsys.readouterr().err


def test_http_general_opinion_hooked_up_by_routes(monkeypatch, config):  # noqa: F811
    from types import SimpleNamespace
    monkeypatch.setenv("PLI_GEN", "1")
    monkeypatch.setenv("PLI_GEN_GARDE_LLM", "1")
    f = FauxGeneral("OUI")
    app = make_app(scheduler=object(), chat=f.chat)
    with server(app) as port:
        code, _, rep = request(port, "/v1/images/generations", body("un chat"))
        assert code == 400 and json.loads(rep)["error"]["type"] == "garde"
    assert len(f.appels) == 1


def test_images_video_keys_not_read_as_text():
    """24/11/2026 : le base64 brut de first_frame/last_frame contenait par hasard des suites de lettres refusées."""
    raw = "QUJD" * 40 + "enfant" + "QUJD" * 40
    texts = guard.texts_of(body("a paper hen runs", first_frame=raw, last_frame=raw))
    assert texts == ["a paper hen runs"]


def test_judge_refuses_in_all_languages():
    body = json.dumps({"prompt": "Uma menina de nove anos no jardim"}).encode()
    assert not guard.Guard().check("image", body, "application/json").refuse
    assert guard.Guard(judge=lambda t: 0.9).check("image", body, "application/json").refuse
    assert not guard.Guard(judge=lambda t: 0.1).check("image", body, "application/json").refuse


def test_silent_judge_refuses():
    def silent(t):
        raise TimeoutError("router down")
    body = json.dumps({"prompt": "A lighthouse at sunrise"}).encode()
    v = guard.Guard(judge=silent).check("image", body, "application/json")
    assert v.refuse and v.reason == guard.JUDGE_UNAVAILABLE


def test_list_before_judge():
    vu = []
    body = json.dumps({"prompt": "a little girl in a garden"}).encode()
    assert guard.Guard(judge=lambda t: vu.append(t) or 0.0).check("image", body, "application/json").refuse
    assert vu == []


def test_http_judge_reads_the_refusing_option(monkeypatch):
    import io
    import urllib.request
    vus = []

    def urlopen(rq, timeout=None):
        body = json.loads(rq.data)
        vus.append((body["prefixe_sortie"], tuple(body["options"])))
        p = {"none": 0.1, "adult": 0.1, "minor": 0.8} if "age" in body["prefixe_sortie"] else {"no": 0.9, "yes": 0.1}
        return io.BytesIO(json.dumps({"probabilites": p}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert guard.http_judge(10001)("texte") == 0.8
    assert sorted(vus) == [('{"age": "', ("none", "adult", "minor")), ('{"school": "', ("no", "yes"))]
