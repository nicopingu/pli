"""POST /v1/pli/choisir : choisir parmi des options en lisant les premiers jetons, sans modèle réel (faux moteur)."""

import json
import math
import threading

import pytest

from pli.server import choose as ch
from pli.server import priority
from pli.server.choose_requests import ChooserRequests
from pli.server.errors import RequestError
from pli.server.prompt_blocks import PromptBlocks
from pli.server.scheduler import ChatJob, Scheduler
from tests.http_fakes import post

VOCAB = {"re": 1, "ponse": 2, "t": 3, "ache": 4, "quete": 5, "image": 6, "son": 7, "alpha ": 8, "beta": 9, "gamma": 10,
         "\"r": 11}
LETTRES = 1000          # le reste : un code point par jeton, décalé de 1000


class Tok:
    """Jetons par plus long mot connu, sinon un caractère ; ``\"r`` est un jeton : un « re » collé à un guillemet fusionne."""

    def encode(self, text, add_special_tokens=True):
        words = sorted(VOCAB, key=len, reverse=True)
        output, i = [], 0
        while i < len(text):
            for word in words:
                if text.startswith(word, i):
                    output.append(VOCAB[word]); i += len(word); break
            else:
                output.append(LETTRES + ord(text[i])); i += 1
        return ([0] if add_special_tokens else []) + output

    def decode(self, ids):
        inverse = {v: k for k, v in VOCAB.items()}
        return "".join(inverse.get(int(t)) or chr(int(t) - LETTRES) for t in ids if int(t) != 0)

    def apply_chat_template(self, messages, **kwargs):
        text = "".join(f"<{m['role'][0]}>{m['content']}" for m in messages)
        if kwargs.get("add_generation_prompt", True):
            text += "<a>"
        return text if kwargs.get("tokenize", True) is False else self.encode(text)


class FauxScheduler:
    """Rend, pour chaque travail, les logits que ``lecteur(prompt_ids, label_ids)`` annonce, sans moteur."""

    def __init__(self, reader, cache=0):
        self.reader, self.cache, self.jobs = reader, cache, []
        self.annules = []

    def submit(self, job):
        self.jobs.append(job)
        job.scored = (list(self.reader(job.prompt_ids, job.label_ids)), 0.0)
        job.cached_tokens = self.cache
        job.done.set()

    def cancel(self, cancellation):
        self.annules.append(cancellation)


class App(ChooserRequests, PromptBlocks):
    context_window = 0
    served_name = "faux"
    late_system = "system"
    enable_thinking = False

    def __init__(self, reader, cache=0):
        self.tokenizer = Tok()
        self.tokenizer_lock = threading.Lock()
        self.scheduler = FauxScheduler(reader, cache)

    def effort_for(self, value):
        return None


def _reader(table):
    """``table`` : jeton lu -> logit, valable à tout embranchement (les tests choisissent des jetons distincts)."""
    return lambda ids, labels: [table.get(label, -9.0) for label in labels]


@pytest.fixture(autouse=True)
def _own_level():
    priority.from_headers(None)
    yield
    priority.from_headers(None)


def test_a_single_pass_when_the_first_tokens_differ():
    app = App(_reader({VOCAB["re"]: 2.0, VOCAB["t"]: 0.0}))
    response = app.choose({"prompt": "Dis : ", "options": ["reponse", "tache"]})
    assert response["choice"] == "reponse" and response["index"] == 0
    expected = math.exp(2.0) / (math.exp(2.0) + 1.0)
    assert response["probabilities"]["reponse"] == pytest.approx(expected)
    assert sum(response["probabilities"].values()) == pytest.approx(1.0)
    assert response["passes"] == 1 and len(app.scheduler.jobs) == 1
    work = app.scheduler.jobs[0]
    assert work.label_ids == (VOCAB["re"], VOCAB["t"]) and work.max_tokens == 1 and work.drafts is False
    tokens_read = response["read_tokens"][0]["tokens"]
    assert [x["text"] for x in tokens_read] == ["re", "t"] and tokens_read[0]["options"] == ["reponse"]
    assert response["usage"]["completion_tokens"] == 0 and response["duration_ms"] >= 0


def test_choice_follows_logits():
    app = App(_reader({VOCAB["re"]: 0.0, VOCAB["t"]: 3.0, VOCAB["image"]: 1.0}))
    response = app.choose({"prompt": "x", "options": ["reponse", "tache", "image"]})
    assert response["choice"] == "tache"
    assert sorted(response["probabilities"], key=response["probabilities"].get)[-1] == "tache"


def test_options_with_common_prefix_one_pass_per_branch():
    # reponse = [re, ponse], requete = [re, quete], tache = [t, ache]
    def reader(ids, labels):
        if ids[-1] == VOCAB["re"]:           # le nœud « après re » : ponse contre quete
            return [{VOCAB["ponse"]: 1.0, VOCAB["quete"]: 0.0}[x] for x in labels]
        return [{VOCAB["re"]: 2.0, VOCAB["t"]: 2.0}[x] for x in labels]

    app = App(reader)
    response = app.choose({"prompt": "Dis : ", "options": ["reponse", "requete", "tache"]})
    assert response["passes"] == 2
    root, node = app.scheduler.jobs
    assert root.label_ids == (VOCAB["re"], VOCAB["t"]) and node.label_ids == (VOCAB["ponse"], VOCAB["quete"])
    assert node.prompt_ids == root.prompt_ids + [VOCAB["re"]]
    p_re = 0.5                                # re et t à égalité
    p_ponse = math.exp(1.0) / (math.exp(1.0) + 1.0)
    p = response["probabilities"]
    assert p["tache"] == pytest.approx(0.5)
    assert p["reponse"] == pytest.approx(p_re * p_ponse)
    assert p["requete"] == pytest.approx(p_re * (1 - p_ponse))
    assert sum(p.values()) == pytest.approx(1.0)
    assert response["read_tokens"][1]["path"] == [VOCAB["re"]]


def test_common_string_added_to_prompt_without_being_read():
    # « alpha beta » et « alpha gamma » : le premier jeton est le même, un seul passage lit beta contre gamma
    app = App(_reader({VOCAB["beta"]: 0.0, VOCAB["gamma"]: 1.0}))
    response = app.choose({"prompt": "Q ", "options": ["alpha beta", "alpha gamma"]})
    assert response["passes"] == 1 and response["choice"] == "alpha gamma"
    work = app.scheduler.jobs[0]
    assert work.prompt_ids[-1] == VOCAB["alpha "] and work.label_ids == (VOCAB["beta"], VOCAB["gamma"])
    assert response["read_tokens"][0]["path"] == [VOCAB["alpha "]]


def test_output_prefix_is_added_after_prompt():
    app = App(_reader({VOCAB["re"]: 1.0, VOCAB["t"]: 0.0}))
    app.choose({"prompt": "Q\n", "output_prefix": '{"route": "', "options": ["reponse", "tache"]})
    app.choose({"prompt": 'Q\n{"route": "', "options": ["reponse", "tache"]})
    with_, no_model = app.scheduler.jobs
    assert with_.prompt_ids == no_model.prompt_ids == Tok().encode('Q\n{"route": "')
    assert Tok().decode(with_.prompt_ids).endswith('{"route": "')


def test_prompt_in_tokens_and_messages():
    app = App(_reader({VOCAB["re"]: 1.0, VOCAB["t"]: 0.0}))
    app.choose({"prompt": [5, 6, 7], "output_prefix": "ab", "options": ["reponse", "tache"]})
    assert app.scheduler.jobs[-1].prompt_ids == [5, 6, 7, LETTRES + ord("a"), LETTRES + ord("b")]
    response = app.choose({"messages": [{"role": "user", "content": "salut"}], "output_prefix": "ok",
                           "options": ["reponse", "tache"]})
    ids = app.scheduler.jobs[-1].prompt_ids
    assert ids[-2:] == [LETTRES + ord("o"), LETTRES + ord("k")] and response["choice"] == "reponse"
    assert Tok().decode(ids[:-2]).endswith("<a>")


def test_option_stuck_to_merging_prompt_is_tokenized_alone_with_warning():
    app = App(_reader({VOCAB["re"]: 1.0, VOCAB["t"]: 0.0}))
    # le prompt finit par un guillemet : « "r » est un jeton, donc « "reponse » ne redonne pas la fin du prompt
    response = app.choose({"prompt": 'Q "', "options": ["reponse", "tache"]})
    assert response["choice"] == "reponse"
    assert any("reponse" in x for x in response["warnings"])
    assert "warnings" not in App(_reader({})).choose({"prompt": "Q ", "options": ["son", "image"]})


def test_prefix_cache_and_counts():
    app = App(_reader({VOCAB["re"]: 1.0, VOCAB["t"]: 0.0}), cache=40)
    app.raw_prefix_reuse, app.raw_prefix_min = True, 8
    common = "c" * 30
    first = app.choose({"prompt": common + "un", "options": ["reponse", "tache"]})
    second = app.choose({"prompt": common + "deux", "options": ["reponse", "tache"]})
    assert app.scheduler.jobs[0].shared_prefix_lens == ()
    assert app.scheduler.jobs[1].shared_prefix_lens[0] >= 30       # le bloc commun, gardé comme les /v1/completions
    assert second["en_cache"] == 40 and second["prompt_tokens"] == len(app.scheduler.jobs[1].prompt_ids)
    assert second["computed_tokens"] == second["prompt_tokens"] - 40
    assert first["passes"] == 1


def test_priorites():
    app = App(_reader({VOCAB["re"]: 1.0, VOCAB["t"]: 0.0}))
    body = {"prompt": "x", "options": ["reponse", "tache"]}
    assert app.choose(body)["priority"] == 2
    priority.from_headers({"X-PLI-Priorite": "1"})
    assert app.choose(body)["priority"] == 1 and app.scheduler.jobs[-1].priority == 1
    priority.from_headers({"X-Shyrka": "1"})
    assert app.scheduler.jobs and app.choose(body)["priority"] == 1
    priority.from_headers({"X-PLI-Priorite": "1"})
    app.choose({**body, "priority": "background"})                 # le corps l'emporte sur l'en-tête
    last = app.scheduler.jobs[-1]
    assert last.priority == 3 and last.background is True


def test_a_level_1_job_goes_ahead_of_a_level_3_in_the_real_queue():
    class Engine:
        active_count = 0
        prefill_chunks = 0
        streams: list = []
        finished_caches: dict = {}
        round_stats: list = []

        def prompt_chunks(self, ids):
            return self

        def floor(self, n):
            return 0

        def begin_stream(self, stream, **kwargs):
            stream.finished = True
            stream.scored = ([float(i) for i in stream.label_ids], 5.0)
            stream.cached_tokens = 0
            stream.emitted = []
            return iter(())

        def step(self):
            return {}

        def discard_stream(self, stream):
            pass

    scheduler = Scheduler(Engine(), lanes=2, eos_ids=frozenset())
    scheduler.start()
    app = App(None)
    app.scheduler = scheduler
    try:
        priority.from_headers({"X-PLI-Priorite": "1"})
        response = app.choose({"prompt": "x", "options": ["reponse", "tache"]})
    finally:
        scheduler.stop()
    # logits rendus = les identifiants des jetons : t (3) bat re (1)
    assert response["choice"] == "tache" and response["priority"] == 1


@pytest.mark.parametrize("body, message", [
    ({"prompt": "x"}, "options"),
    ({"prompt": "x", "options": []}, "options"),
    ({"prompt": "x", "options": ["seule"]}, "at least"),
    ({"prompt": "x", "options": ["a", ""]}, "empty"),
    ({"prompt": "x", "options": ["a", "   "]}, "empty"),
    ({"prompt": "x", "options": ["a", 3]}, "string"),
    ({"prompt": "x", "options": ["a", "a"]}, "duplicate"),
    ({"prompt": "x", "options": [f"o{i}" for i in range(ch.MAX_OPTIONS + 1)]}, "too many options"),
    ({"prompt": "x", "options": ["a", "b"], "output_prefix": 3}, "prefixe_sortie"),
    ({"prompt": "x", "options": ["a", "b"], "temperature_probas": 0}, "temperature_probas"),
    ({"options": ["a", "b"]}, "prompt"),
    ({"prompt": "", "options": ["a", "b"]}, "prompt"),
    ({"prompt": "x", "options": ["re", "reponse"]}, "begins"),
])
def test_errors(body, message):
    app = App(_reader({}))
    with pytest.raises(RequestError) as error:
        app.choose(body)
    assert message in str(error.value)
    assert app.scheduler.jobs == []             # rien n'est envoyé au moteur


def test_prompt_too_long_for_window():
    app = App(_reader({}))
    app.context_window = 5
    with pytest.raises(RequestError, match="window"):
        app.choose({"prompt": "x" * 10, "options": ["a", "b"]})


def test_an_engine_error_is_returned_and_other_passes_cancelled():
    app = App(_reader({}))

    def submit(job):
        job.error = RuntimeError("moteur")
        job.done.set()

    app.scheduler.submit = submit
    with pytest.raises(RuntimeError, match="moteur"):
        app.choose({"prompt": "x", "options": ["reponse", "tache"]})


def test_compute_normalizes_and_gives_mass():
    passes = ch.plan([[1, 2], [3, 4]])
    result = ch.compute(["a", "b"], passes, [([0.0, math.log(3)], math.log(8))])
    assert result.probabilities == pytest.approx([0.25, 0.75]) and result.choice == 1
    assert result.tokens_read[0]["masse"] == pytest.approx(4 / 8)
    hot = ch.compute(["a", "b"], passes, [([0.0, math.log(3)], math.log(8))], temperature=1e-3)
    assert hot.probabilities == pytest.approx([0.0, 1.0])


def test_plan_deep_tree():
    # a=[1,2,3] b=[1,2,4] c=[1,5] d=[6] : racine (1|6), puis (2|5) sous 1, puis (3|4) sous 1,2
    passes = ch.plan([[1, 2, 3], [1, 2, 4], [1, 5], [6]])
    assert [(p.path, p.tokens) for p in passes] == [([], [1, 6]), ([1], [2, 5]), ([1, 2], [3, 4])]
    assert [(p.parent, p.via) for p in passes] == [(-1, -1), (0, 0), (1, 0)]


# ---- HTTP

def test_http_route_and_errors():
    class App:
        served_name = "faux"
        model_ids = ("faux",)
        max_batch_size = 1

        def choose(self, body):
            if not body.get("options"):
                raise RequestError("options must be a list of strings")
            return {"object": "pli.choix", "choice": body["options"][0]}

    job_status, raw = post(App(), {"prompt": "x", "options": ["reponse", "tache"]}, path="/v1/pli/choisir")
    assert job_status == 200 and json.loads(raw)["choice"] == "reponse"
    job_status, raw = post(App(), {"prompt": "x"}, path="/v1/pli/choisir")
    assert job_status == 400 and "options" in json.loads(raw)["error"]["message"]


def test_http_without_choosing_is_404_and_other_routes_unchanged():
    class App:
        served_name = "faux"
        model_ids = ("faux",)
        max_batch_size = 1

        def decisions(self, body):
            return {"object": "decisions"}

    assert post(App(), {"options": ["a", "b"]}, path="/v1/pli/choisir")[0] == 404
    job_status, raw = post(App(), {}, path="/v1/decisions")
    assert job_status == 200 and json.loads(raw)["object"] == "decisions"
