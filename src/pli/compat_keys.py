"""PLI 7.7: configuration keys and event fields are English. The French names of PLI 7.6 are accepted one version.

Reading (configuration files, catalogs, state files written by 7.6): ``english(obj, source)`` gives the same object
with English keys. An old key is read as its English name, once per file a line says which ones were found
("[pli] multi.toml: old key names read as English (accepted until PLI 7.8): memoire_go -> memory_gb"). When a file
holds both names, the English one wins (two lists, such as
[[model]] and [[modele]], are put together).

Writing (``/health``, ``/running``, the web page API, the event log): ``out(obj)`` adds, next to each English key, its
French name of 7.6 with the same value, only when ``PLI_OLD_KEYS=1``: readers that were not moved to the English names
keep working during the transition. Off by default (and in the tests).

Names chosen by the user stay as they are: the children of ``parameters``, ``env``, ``argv``, ``alias``, ``headers``,
``options`` and of a request's ``messages``, ``tools``, ``response_format``, ``metadata``, ``input`` are never translated; the names under ``models``, ``voice``, ``families`` (a model, a voice, a family)
are kept and only their contents are read.
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Any

OLD_TO_NEW: dict[str, str] = {
    'acceptations': 'acceptances',
    'acceptee': 'accepted',
    'accepter': 'accept',
    'acceptes_ecrit': 'accepted_written',
    'acceptes_glouton': 'greedy_accepted',
    'actif': 'active',
    'actifs': 'running',
    'activite': 'activity',
    'activite_age_s': 'activity_age_s',
    'adresse': 'address',
    'adresses': 'addresses',
    'aiguillage': 'routing',
    'aiguillage_mode': 'routing_mode',
    'aiguillage_octets_max': 'routing_max_bytes',
    'aiguillage_seuil': 'routing_threshold',
    'aiguillage_vers': 'route_to',
    'alertes': 'alerts',
    'anciens': 'old',
    'annexes_pretables': 'lendable_annexes',
    'ant_occupe_min': 'ant_busy_min',
    'ant_vers': 'ant_to',
    'appairer': 'pair',
    'appel': 'call',
    'apres_s': 'after_s',
    'argv_enfant': 'child_argv',
    'arret': 'halt',
    'arret_inactif_s': 'idle_stop_s',
    'arret_s': 'stop_s',
    'arreter': 'stop',
    'attendre': 'wait',
    'attendue': 'expected',
    'attente': 'waiting',
    'attente_chargement_s': 'load_wait_s',
    'attente_get_s': 'get_wait_s',
    'attente_max_s': 'max_wait_s',
    'attente_memoire_s': 'memory_wait_s',
    'attente_pret_s': 'ready_wait_s',
    'attente_requetes_s': 'requests_wait_s',
    'attente_retour_s': 'return_wait_s',
    'attente_s': 'wait_s',
    'attentes': 'waits',
    'autre': 'other',
    'avant': 'before',
    'avec_principal': 'with_main',
    'avertissements': 'warnings',
    'bibliotheque': 'library',
    'binaire': 'binary',
    'bloc': 'block',
    'blocs': 'blocks',
    'budget_octets': 'budget_bytes',
    'cache_fusions': 'cache_merges',
    'cache_limit_go': 'cache_limit_gb',
    'candidats': 'candidates',
    'catalogue': 'catalog',
    'catalogue_prive': 'private_catalog',
    'catalogues': 'catalogs',
    'certificat': 'certificate',
    'chargements': 'loads',
    'charger': 'load',
    'charger_au_demarrage': 'load_at_startup',
    'chemin': 'path',
    'chemin_natif': 'native_path',
    'chemins': 'paths',
    'choix': 'choices',
    'cible': 'target',
    'cibles': 'targets',
    'classe': 'class',
    'cle': 'key',
    'cle_env': 'key_env',
    'cle_fichier': 'key_file',
    'cles': 'keys',
    'commande': 'command',
    'commandes': 'commands',
    'compter': 'count',
    'connexion': 'connection',
    'controle': 'check',
    'controler': 'check',
    'controles': 'checks',
    'copie': 'copy',
    'copier': 'copy_fn',
    'couche': 'layer',
    'couches': 'layers',
    'de_cote_pour': 'aside_for',
    'de_cote_s': 'aside_s',
    'debut': 'start',
    'decharge_attente_s': 'unload_wait_s',
    'decodage': 'decoding',
    'defaut': 'default',
    'defauts': 'defaults',
    'delai_decharge_s': 'unload_delay_s',
    'demande': 'request',
    'demarrer': 'start',
    'departs': 'starts',
    'depuis': 'since',
    'depuis_s': 'since_s',
    'dernier': 'last',
    'dernier_usage': 'last_used',
    'dispo_min_echange_octets': 'swap_available_min_bytes',
    'disponible_octets': 'available_bytes',
    'disques': 'disks',
    'donnees': 'data',
    'dossier': 'directory',
    'dossier_config': 'config_dir',
    'dossier_etat': 'state_dir',
    'dossier_fusions': 'merges_dir',
    'doute': 'doubt',
    'drapeau': 'flag',
    'duree': 'duration',
    'duree_ms': 'duration_ms',
    'duree_s': 'duration_s',
    'echange_dispo_min_go': 'swap_available_min_gb',
    'echange_mo': 'swap_mb',
    'echecs': 'failures',
    'echecs_max': 'max_failures',
    'ecrire': 'write',
    'ecrits': 'written',
    'ecriture': 'write',
    'empreinte': 'fingerprint',
    'empreintes': 'fingerprints',
    'en_attente': 'pending',
    'enfant': 'child',
    'entete': 'header',
    'entetes': 'headers',
    'entree': 'entry',
    'entrees': 'entries',
    'envoye': 'sent',
    'envoyer': 'send',
    'epingle': 'pinned',
    'epingles': 'pinned_list',
    'equite': 'fairness',
    'erreur': 'error',
    'erreurs': 'errors',
    'essais': 'tries',
    'etages': 'stages',
    'etages_memoire_go': 'stages_memory_gb',
    'etape': 'step',
    'etapes': 'steps',
    'etapes_retouche': 'edit_steps',
    'etat': 'state',
    'evenement': 'event',
    'faire': 'make',
    'fait': 'done',
    'famille': 'family',
    'familles': 'families',
    'fermer': 'close',
    'fichier': 'file',
    'fichier_erreur': 'error_file',
    'fichier_pid': 'pid_file',
    'fichiers': 'files',
    'fils': 'threads',
    'fin': 'end',
    'fin_t': 'end_t',
    'fixe_octets': 'fixed_bytes',
    'fondre_system': 'merge_system',
    'fourmi': 'ant',
    'garde_general': 'keep_general',
    'garder': 'keep',
    'gen_pression': 'gen_pressure',
    'general_charge': 'general_loaded',
    'general_etat': 'general_state',
    'generer': 'generate',
    'graphie': 'spelling',
    'guidance_retouche': 'edit_guidance',
    'historique': 'history',
    'horaire': 'scheduler',
    'hote': 'host',
    'inactivite_s': 'inactivity_s',
    'indice': 'index',
    'intervalle': 'interval',
    'intervalle_s': 'interval_s',
    'jeton': 'token',
    'jeton_fichier': 'token_file',
    'jetons': 'tokens',
    'jetons_calcules': 'computed_tokens',
    'jetons_lus': 'read_tokens',
    'jetons_prompt': 'prompt_tokens',
    'journal': 'log',
    'lancer': 'launch',
    'largeur': 'width',
    'lecteur': 'reader',
    'lecture': 'reading',
    'lecture_disque': 'disk_read',
    'lecture_disque_config': 'disk_read_config',
    'lecture_disque_fichier': 'disk_read_file',
    'lecture_s': 'read_s',
    'libelle': 'label',
    'liberer': 'release',
    'liberer_encodeur': 'release_encoder',
    'liberes_octets': 'released_bytes',
    'libre': 'free',
    'libre_go': 'free_gb',
    'licence': 'license',
    'licence_url': 'license_url',
    'lignes': 'lines',
    'limite': 'limit',
    'limites': 'limits',
    'liste': 'listing',
    'lora_memoire': 'lora_memory',
    'lora_natif': 'lora_native',
    'lot': 'batch',
    'lu': 'read_from',
    'lus': 'tokens_read',
    'manque_go': 'missing_gb',
    'manque_octets': 'missing_bytes',
    'marge_go': 'margin_gb',
    'marge_octets': 'margin_bytes',
    'memoire': 'memory',
    'memoire_go': 'memory_gb',
    'memoire_go_resident': 'resident_memory_gb',
    'memoire_go_retouche': 'edit_memory_gb',
    'memoire_go_stream': 'stream_memory_gb',
    'memoire_octets': 'memory_bytes',
    'mesure': 'measure',
    'mesurer': 'measure',
    'mettre_de_cote': 'set_aside',
    'mis_de_cote': 'set_aside',
    'mise_de_cote': 'set_aside',
    'mises_de_cote': 'set_asides',
    'mlx_audio_importe': 'mlx_audio_imported',
    'modele': 'model',
    'modele_chemin': 'model_path',
    'modele_demande': 'requested_model',
    'modele_reel': 'real_model',
    'modeles': 'models',
    'morceau': 'chunk',
    'morceaux': 'chunks',
    'morts': 'deaths',
    'moteur': 'engine',
    'moteurs': 'engines',
    'mots_declencheurs': 'trigger_words',
    'mouvements': 'movements',
    'natif': 'native',
    'niveau': 'level',
    'niveau1': 'level1',
    'nom': 'name',
    'nom_amont': 'upstream_name',
    'nom_fichier': 'file_name',
    'noms': 'names',
    'nuit': 'night',
    'occupe': 'busy',
    'octets': 'nbytes',
    'ombre': 'shadow',
    'origine': 'origin',
    'par': 'by',
    'parallele': 'parallel',
    'parallele_video': 'video_parallel',
    'parametres': 'parameters',
    'partie': 'part',
    'pause_echec_s': 'failure_pause_s',
    'perte': 'loss',
    'petit': 'small',
    'place_attente_s': 'room_wait_s',
    'place_fichier': 'room_file',
    'places': 'slots',
    'plafonner': 'cap',
    'planifier': 'plan',
    'pli_statut': 'pli_status',
    'poids_entraines': 'trained_weights',
    'porte': 'gate',
    'portee': 'span',
    'pour': 'for_family',
    'prefixe_sortie': 'output_prefix',
    'prendre': 'take',
    'preregles': 'presets',
    'preregles_source': 'presets_source',
    'pression': 'pressure',
    'pression_echange_mo': 'swap_pressure_mb',
    'pression_echange_octets': 'swap_pressure_bytes',
    'pression_mise_de_cote': 'set_aside_pressure',
    'principal': 'main',
    'priorite': 'priority',
    'prive': 'private',
    'probabilite': 'probability',
    'probabilites': 'probabilities',
    'profils': 'profiles',
    'progres': 'progress',
    'raison': 'reason',
    'rappel_fichier': 'recall_file',
    'rechargee': 'reloaded',
    'refusee': 'refused',
    'reglages': 'settings',
    'regles': 'rules',
    'rendre': 'give_back',
    'rendu': 'render',
    'reponse': 'response',
    'reprises': 'resumes',
    'requete': 'request',
    'requis': 'required',
    'requis_octets': 'required_bytes',
    'reserve_go': 'reserve_gb',
    'reserve_octets': 'reserve_bytes',
    'reserve_voix_octets': 'voice_reserve_bytes',
    'residente': 'resident',
    'ressource': 'resource',
    'resultat': 'result',
    'resultats': 'results',
    'retenu': 'held',
    'retenue_generation': 'generation_hold',
    'retouche': 'edit',
    'retouche_seule': 'edit_only',
    'retours': 'returns',
    'reveil_par': 'wake_by',
    'sans_reseau': 'without_network',
    'sante': 'health',
    'secondes': 'seconds',
    'secondes_chargement': 'load_seconds',
    'secondes_decodage': 'decode_seconds',
    'secondes_diffusion': 'diffusion_seconds',
    'secondes_encodage': 'encode_seconds',
    'secondes_fusion': 'merge_seconds',
    'secondes_generation': 'generation_seconds',
    'secondes_pause': 'pause_seconds',
    'secondes_rendu': 'render_seconds',
    'selecteur': 'selector',
    'serveur': 'server',
    'serveur_simule': 'sim_server',
    'serveur_tls': 'tls_server',
    'seuil_echange_mo': 'swap_threshold_mb',
    'seuil_echange_octets': 'swap_threshold_bytes',
    'seule': 'alone',
    'simule': 'simulated',
    'souple_octets': 'soft_bytes',
    'statut': 'status',
    'statut_raison': 'status_reason',
    'stream_blocs': 'stream_blocks',
    'stream_couches_te': 'stream_te_layers',
    'stream_disque': 'stream_disk',
    'stream_gio_encodeur': 'stream_gib_encoder',
    'stream_gio_lus': 'stream_gib_read',
    'stream_gio_par_pas': 'stream_gib_per_step',
    'stream_profondeur': 'stream_depth',
    'suivre': 'follow',
    'superviseur': 'supervisor',
    'sur_moteur': 'on_engine',
    'synthese': 'synthesis',
    'tache': 'task',
    'taille': 'size',
    'taille_go': 'size_gb',
    'taille_octets': 'size_bytes',
    'taux': 'rate',
    'telechargement': 'download',
    'telechargements': 'downloads',
    'texte': 'text',
    'titre': 'title',
    'toile': 'canvas',
    'tranche_s': 'slice_s',
    'tronque': 'truncated',
    'tts_charge': 'tts_loaded',
    'valider': 'validate',
    'verifier': 'check',
    'vide': 'empty',
    'video_attente_memoire_s': 'video_memory_wait_s',
    'video_parallele_general': 'video_parallel_general',
    'video_reserve_voix_go': 'video_voice_reserve_gb',
    'vitesse': 'speed',
    'vivant': 'alive',
    'voix': 'voice',
    'vue': 'view',
}

OPAQUE = frozenset({"parameters", "parametres", "env", "argv", "alias", "headers", "options",
                    "messages", "tools", "tool_choice", "response_format", "metadata", "input"})   # user content
NAMED = frozenset({"models", "modeles", "voice", "voix", "families", "familles"})
UNTIL = "PLI 7.8"

NEW_TO_OLD: dict[str, list[str]] = {}
for _o, _n in OLD_TO_NEW.items():
    NEW_TO_OLD.setdefault(_n, []).append(_o)
NEW_TO_OLD.setdefault("choice", []).append("choix")   # 7.7.1: the option chosen by /v1/pli/choose (choix of 7.6)

_said: set[tuple[str, frozenset[str]]] = set()
_lock = threading.Lock()


def old_keys_out() -> bool:
    return os.environ.get("PLI_OLD_KEYS", "0") == "1"


def english(obj: Any, source: str = "", *, warn: bool = True) -> Any:
    """``obj`` with its French keys of 7.6 renamed to English (a new object; ``obj`` is not changed)."""

    found: dict[str, str] = {}
    res = _english(obj, found, named=False)
    if found and warn:
        key = (source, frozenset(found))
        with _lock:
            first = key not in _said
            _said.add(key)
        if first:
            pairs = ", ".join(f"{o} -> {n}" for o, n in sorted(found.items()))
            print(f"[pli] {source or 'configuration'}: old key names read as English (accepted until {UNTIL}): {pairs}",
                  file=sys.stderr, flush=True)
    return res


def _english(obj: Any, found: dict[str, str], named: bool) -> Any:
    if isinstance(obj, list):
        return [_english(v, found, False) for v in obj]
    if not isinstance(obj, dict):
        return obj
    out: dict[Any, Any] = {}
    for k, v in obj.items():
        if named or not isinstance(k, str):
            out[k] = _english(v, found, False)
            continue
        n = OLD_TO_NEW.get(k)
        if n is not None:
            found[k] = n
            if n in obj:
                if isinstance(obj[n], list) and isinstance(v, list):    # [[model]] and [[modele]]: both kept
                    out[n] = _english(obj[n], found, False) + _english(v, found, False)
                continue                                  # both names: the English one wins
        if k in out:                                      # the English list already took the old one
            continue
        key = n or k
        if key in OPAQUE:
            out[key] = v
        else:
            out[key] = _english(v, found, key in NAMED)
    return out


def with_old(obj: Any, named: bool = False) -> Any:
    """``obj`` with, next to each English key, its French name of 7.6 (same value)."""

    if isinstance(obj, list):
        return [with_old(v) for v in obj]
    if not isinstance(obj, dict):
        return obj
    out: dict[Any, Any] = {}
    for k, v in obj.items():
        if named or not isinstance(k, str):
            out[k] = with_old(v)
            continue
        val = v if k in OPAQUE else with_old(v, k in NAMED)
        out[k] = val
        for o in NEW_TO_OLD.get(k, ()):
            if o not in obj:
                out.setdefault(o, val)
    return out


# options of the generation children, renamed in 7.7; the French ones are accepted one version
OLD_FLAGS = {"--catalog": "--catalogue", "--voices": "--voix", "--outputs": "--sorties"}


def argv_value(argv: list[str], flag: str) -> str | None:
    """The value after ``flag`` (or its French name of 7.6) in a child's argv; None when neither is there."""

    for f in (flag, OLD_FLAGS.get(flag)):
        if f and f in argv[:-1]:
            return str(argv[argv.index(f) + 1])
    return None


def out(obj: Any) -> Any:
    """What PLI writes for its readers: ``obj``, plus the French names of 7.6 when ``PLI_OLD_KEYS=1``."""

    return with_old(obj) if old_keys_out() else obj
