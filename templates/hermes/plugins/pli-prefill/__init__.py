"""pli-prefill : la base du prompt de Hermes lue d'avance par PLI (PLI 6.2, P2), sans modifier Hermes.

Hermes construit son prompt système une fois par session (étages stable, contexte, volatil) puis l'envoie à chaque tour.
PLI garde les points de reprise de ses blocs système (en mémoire, et sur disque pour les blocs épinglés) : un tour qui
commence par la même base ne la relit pas. Après un redémarrage, le premier tour la relit en entier (environ 50 000
jetons pour Hermes sur c3po).

Le plugin :
- middleware ``llm_request`` (lecture seule : il ne change rien à la requête) : quand la requête part vers PLI (provider ou
  base_url des réglages), garde la base du prompt, à
  savoir le modèle, les messages ``system`` / ``developer`` de tête et les outils, dans
  ``~/.hermes/pli-prefill/base.json`` si son empreinte a changé ; rien n'est envoyé (la vraie requête la lit déjà) ;
- au chargement du plugin (démarrage de Hermes), après ``delai_s`` (20 s par défaut), envoie la base gardée à
  ``POST {base_url}/pli/prefill`` : PLI la lit en priorité de fond et garde ses points de reprise sans répondre. Un PLI
  sans cette route (404) est laissé tranquille.

Kill switch : ``PLI_PREFILL_DISABLE=1`` (lu à chaque appel).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PLUGIN = "pli-prefill"
DEFAUT_PROVIDER = "c3po-protocole"
_TRUTHY = {"1", "true", "yes", "on"}
_derniere: dict[str, str] = {}


def _desactive() -> bool:
    return os.environ.get("PLI_PREFILL_DISABLE", "").strip().lower() in _TRUTHY


def _dossier() -> Path:
    racine = os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes")
    return Path(racine) / "pli-prefill"


def _reglages() -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config
        r = (((load_config() or {}).get("plugins") or {}).get("entries") or {}).get(PLUGIN) or {}
        return dict(r.get("settings") or {})
    except Exception:  # noqa: BLE001
        return {}


def _point_d_acces(reglages: dict[str, Any]) -> tuple[str, str]:
    base_url = str(reglages.get("base_url") or "").strip().rstrip("/")
    key_env = str(reglages.get("key_env") or "").strip()
    if not base_url or not key_env:
        try:
            from hermes_cli.config import load_config
            prov = ((load_config() or {}).get("providers") or {}).get(str(reglages.get("provider") or DEFAUT_PROVIDER)) or {}
        except Exception:  # noqa: BLE001
            prov = {}
        base_url = base_url or str(prov.get("base_url") or prov.get("api") or "").strip().rstrip("/")
        key_env = key_env or str(prov.get("key_env") or "").strip()
    cle = ""
    if key_env:
        try:
            from agent.secret_scope import get_secret_str
            cle = get_secret_str(key_env).strip()
        except Exception:  # noqa: BLE001
            cle = os.environ.get(key_env, "").strip()
    return base_url, cle


def base_du_prompt(corps: dict[str, Any]) -> dict[str, Any] | None:
    """Le modèle, les messages système de tête et les outils d'une requête chat ; None sans message système."""
    messages = corps.get("messages")
    if not isinstance(messages, list):
        return None
    tete = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("system", "developer"):
            break
        tete.append({"role": m["role"], "content": m.get("content")})
    if not tete:
        return None
    base: dict[str, Any] = {"model": corps.get("model"), "messages": tete}
    if corps.get("tools"):
        base["tools"] = corps["tools"]
    return base


def empreinte(base: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(base, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]


def _concerne(provider: str, base_url: str, reglages: dict[str, Any]) -> bool:
    voulu = str(reglages.get("provider") or DEFAUT_PROVIDER).strip().lower()
    url, _ = _point_d_acces(reglages) if not reglages.get("base_url") else (str(reglages["base_url"]), "")
    return (provider or "").strip().lower() == voulu or (bool(url) and (base_url or "").rstrip("/").lower() == url.rstrip("/").lower())


def garder(base: dict[str, Any], dossier: Path | None = None) -> bool:
    """Écrit la base si son empreinte a changé (écriture atomique) ; True si écrite."""
    dossier = dossier or _dossier()
    e = empreinte(base)
    if _derniere.get(str(dossier)) == e:
        return False
    dossier.mkdir(parents=True, exist_ok=True)
    fichier = dossier / "base.json"
    try:
        if fichier.exists() and json.loads(fichier.read_text(encoding="utf-8")).get("empreinte") == e:
            _derniere[str(dossier)] = e
            return False
    except (OSError, ValueError):
        pass
    fd, tmp = tempfile.mkstemp(dir=dossier, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"empreinte": e, "date": time.time(), "base": base}, f, ensure_ascii=False)
    os.chmod(tmp, 0o600)
    os.replace(tmp, fichier)
    _derniere[str(dossier)] = e
    return True


def _requete(**kw: Any) -> None:
    """Middleware llm_request en lecture seule. Le hook pre_api_request ne convient pas : sa copie de la requête est
    tronquée au-delà de HERMES_PLUGIN_PAYLOAD_MAX_CHARS (50 000 caractères), bien moins que le prompt de Hermes."""
    if _desactive():
        return None
    try:
        reglages = _reglages()
        if not _concerne(str(kw.get("provider") or ""), str(kw.get("base_url") or ""), reglages):
            return None
        corps = kw.get("request") or {}
        base = base_du_prompt(corps) if isinstance(corps, dict) else None
        if base is not None:
            garder(base)
    except Exception as exc:  # noqa: BLE001 - jamais de tour cassé par ce plugin
        logger.debug("pli-prefill : %s", exc)
    return None


def envoyer(base_url: str, cle: str, base: dict[str, Any], timeout: float = 900.0) -> dict[str, Any] | None:
    """POST {base_url}/pli/prefill ; la réponse de PLI, ou None (route absente, erreur)."""
    import httpx
    r = httpx.post(f"{base_url}/pli/prefill", json=base, headers={"Authorization": f"Bearer {cle}",
                   "X-PLI-Source": "hermes-pli-prefill"}, timeout=timeout, trust_env=False)
    if r.status_code != 200:
        logger.info("pli-prefill : PLI répond %s (%s)", r.status_code, r.text[:120])
        return None
    return r.json()


def _au_demarrage() -> None:
    reglages = _reglages()
    time.sleep(float(reglages.get("delai_s") or 20))
    if _desactive():
        return
    fichier = _dossier() / "base.json"
    try:
        donnees = json.loads(fichier.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    base_url, cle = _point_d_acces(reglages)
    if not base_url or not cle:
        return
    try:
        rep = envoyer(base_url, cle, donnees["base"])
        if rep is not None:
            _derniere[str(_dossier())] = donnees.get("empreinte", "")
            logger.info("pli-prefill : base lue par PLI (%s jetons, %s déjà en cache)",
                        rep.get("prompt_tokens"), rep.get("cached_tokens"))
    except Exception as exc:  # noqa: BLE001
        logger.info("pli-prefill : envoi impossible : %s", exc)


def register(ctx) -> None:
    ctx.register_middleware("llm_request", _requete)
    if not _desactive():
        threading.Thread(target=_au_demarrage, name="pli-prefill", daemon=True).start()
