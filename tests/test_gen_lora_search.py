"""PLI 7: search of LoRA and models (gen/lora_search.py), Civitai and Hugging Face answers simulated."""

from types import SimpleNamespace

import pytest

from pli.gen import lora_search


def civitai_response():
    return {"items": [
        {"id": 1, "name": "Turbo LoRA", "type": "LORA", "nsfw": False, "tags": ["style"],
         "description": "<p>Use strength 0.8 with 8 steps, cfg 1</p>", "stats": {"downloadCount": 10},
         "modelVersions": [{"id": 11, "baseModel": "MiniMax H3", "downloadUrl": "https://civitai.com/api/download/models/11",
                            "trainedWords": ["turbo"], "files": [{"primary": True, "sizeKB": 2048}]}]},
        {"id": 2, "name": "Other base", "type": "LORA", "modelVersions": [{"id": 21, "baseModel": "SDXL 1.0"}]},
        {"id": 3, "name": "teen style", "type": "LORA", "modelVersions": [{"id": 31, "baseModel": "MiniMax H3"}]},
    ]}


def test_civitai_documented_parameters_base_filter_and_age_rule(monkeypatch):
    vus = {}
    monkeypatch.setenv("CIVITAI_API_KEY", "k")

    def get(url, en_tetes, delay):
        vus["url"], vus["en_tetes"] = url, en_tetes
        return civitai_response()
    r = lora_search.civitai("turbo", base="minimax h3", get=get)
    assert "query=turbo" in vus["url"] and "types=LORA" in vus["url"] and "limit=20" in vus["url"]
    assert vus["en_tetes"] == {"Authorization": "Bearer k"}
    assert [x["id"] for x in r] == [1]                         # other base filtered, minor-evoking name dropped
    x = r[0]
    assert x["presets"] == {"force": 0.8, "pas": 8, "guidage": 1.0} and x["trigger_words"] == ["turbo"]
    assert x["size_bytes"] == 2048 * 1024 and x["url"] == "https://civitai.com/models/1"
    with pytest.raises(ValueError):
        lora_search.civitai("x", type_="Inconnu", get=get)


def test_huggingface_task_and_age_rule():
    vus = {}

    class Api:
        def list_models(self, **kw):
            vus.update(kw)
            return [SimpleNamespace(id="a/b-mlx", tags=["mlx", "base_model:x/y"], pipeline_tag="text-to-image", downloads=5),
                    SimpleNamespace(id="c/loli-lora", tags=[], pipeline_tag="text-to-image", downloads=9)]
    r = lora_search.huggingface("b", task="image", api=Api())
    assert vus["pipeline_tag"] == "text-to-image" and vus["search"] == "b"
    assert [x["id"] for x in r] == ["a/b-mlx"] and r[0]["mlx"] and r[0]["base"] == "x/y"


def test_search_reports_a_source_down_and_keeps_the_other(monkeypatch):
    monkeypatch.setattr(lora_search, "civitai", lambda *a, **k: (_ for _ in ()).throw(OSError("réseau")))
    monkeypatch.setattr(lora_search, "huggingface", lambda *a, **k: [{"source": "huggingface", "id": "x"}])
    r = lora_search.search("x")
    assert r["results"] == [{"source": "huggingface", "id": "x"}] and "civitai" in r["errors"]


def test_page_route_reads_its_query(monkeypatch):
    from types import SimpleNamespace
    from pli.webui import server
    vus = {}
    monkeypatch.setattr(lora_search, "search", lambda text, **kw: vus.update(text=text, **kw) or {"results": [], "errors": {}})
    classe = next(v for v in vars(server).values() if isinstance(v, type) and hasattr(v, "_search"))
    h = SimpleNamespace(path="/ui/api/search?q=minimax+h3&source=civitai&tache=video&limit=500")
    assert classe._search(h) == {"results": [], "errors": {}}
    assert vus["text"] == "minimax h3" and vus["source"] == "civitai" and vus["task"] == "video" and vus["limit"] == 50
    assert classe._search(SimpleNamespace(path="/ui/api/search?q=")) == {"results": [], "errors": {}}


def test_nsfw_hidden_by_default_shown_on_request_age_rule_always():
    """PLI 7.0.1: NSFW hidden by default; shown with nsfw; a result that evokes a minor is never shown."""
    items = {"items": [
        {"id": 1, "name": "style aquarelle", "nsfw": False, "modelVersions": [{"id": 10, "baseModel": "Flux.1 D"}]},
        {"id": 2, "name": "adult style", "nsfw": True, "modelVersions": [{"id": 20, "baseModel": "Flux.1 D"}]},
        {"id": 3, "name": "teen pose", "nsfw": True, "modelVersions": [{"id": 30, "baseModel": "Flux.1 D"}]}]}
    vus = []
    def get(url, en_tetes, delay):
        vus.append(url)
        return items
    assert [x["id"] for x in lora_search.civitai("x", get=get)] == [1]
    assert "nsfw=false" in vus[-1]
    assert [x["id"] for x in lora_search.civitai("x", get=get, nsfw=None)] == [1, 2]
    assert "nsfw=" not in vus[-1]

    class M:
        def __init__(self, i, tags):
            self.id, self.tags, self.pipeline_tag, self.downloads = i, tags, "text-to-image", 1
    class Api:
        def list_models(self, **kw):
            return [M("a/sfw", ["lora"]), M("a/adult", ["lora", "not-for-all-audiences"]), M("a/loli", ["lora"])]
    assert [x["id"] for x in lora_search.huggingface("x", api=Api())] == ["a/sfw"]
    assert [x["id"] for x in lora_search.huggingface("x", api=Api(), nsfw=True)] == ["a/sfw", "a/adult"]
