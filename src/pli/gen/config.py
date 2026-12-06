"""Configuration of generation families (PLI_GEN_CONFIG, JSON file) and activation (PLI_GEN=1).

File format:

    {"reserve_go": 6,
     "familles": {"image": {"argv": ["{python}", "-m", "pli.gen.child_sim", "--port", "{port}"],
                            "port": 18101, "memoire_go": 8, "delai_decharge_s": 300, "sante_delai_s": 60}}}

Famille video : {"argv": ["{python}", "-m", "pli.gen.child_video", "--port", "{port}", "--catalogue", CHEMIN,
"--sorties", DOSSIER], "memoire_go": 12, "delai_decharge_s": 0, ...} (see gen/exemple_config.json and
docs/gen/catalogue-video.exemple.json); 12 GB = need with --ssd-streaming, the video then runs next to the general model.

« {python} » becomes the server interpreter, « {port} » the family port. Memory: « memoire_go » or
« memoire_octets ». Optional file key: seuil_echange_mo.
Optional catalogue_prive key (path or list of private LoRA TOML files, gen/private_catalog.py): passed to child processes
only (PLI_GEN_CATALOGUE_PRIVE in their environment), to avoid changing the server checkpoint key.
The voice assistant's role during a video (optional file keys, absent = previous behavior):
  video_parallele_general (integer >= 1): general model generations at once while a video job runs;
  video_reserve_voix (boolean): a video only starts if memory also covers the audio family (otherwise it waits,
    « memoire_voix »); video_reserve_voix_go (reserve, default: that of the audio family); video_attente_memoire_s;
  video_pause_voix (boolean): h3 paused during a voice or transcription.
Disk reads (PLI 5.8.1, optional key « lecture_disque »): {"video": true, "image": false}. true = the weights are read from the
  SSD (video: h3 --ssd-streaming; image: FLUX 3 Klein blocks, stream_disque), false = they stay in memory. Stronger than
  the catalogues (« ssd_streaming », « stream_disque »); a family left out of the key follows its catalogue as before. The
  file is read again when it changes: the value applies to the next generation request, without restarting anything. A
  request can force its own choice (« lecture_disque »: true or false in the body), stronger than the key.
Room asked of the bench queue (PLI 5.6.4, optional): place_fichier (path of the request file the queue reads),
  place_attente_s (wait for the memory, default 120).
Set-aside under memory pressure (PLI 6.1.2, optional): pression_mise_de_cote (boolean, default false),
  pression_echange_mo (2048: swap growth that sets it aside), pression_tranche_s (120), pression_tranche_max_s (600);
  see gen/supervisor.py. Optional keys: relais_delai_s, watch_swap, reserve_go (family reserve, replaces file one).
  env_removed (PLI 5.8.9): variables of the server's environment the child does not get (default: image without
  MLX_MAX_OPS_PER_BUFFER and MLX_MAX_MB_PER_BUFFER, the 27B's command buffer sizes; [] = everything inherited).
Keeping in memory (PLI 7.2, optional family keys): « garde » = « toujours » (never stopped for inactivity, for a text
  request or by the swap guard), « selon_memoire » (default, the rules above) or « a_la_demande » (stopped as soon as it is
  idle); « etages » (integer): stages kept in memory, passed to the child as PLI_GEN_ETAGES for the engines that load
  by stages. File key « garde_general »: « toujours » (default: the general model is never set aside under pressure,
  even with pression_mise_de_cote) or « selon_memoire » (the set-aside of PLI 6.1.2 as before).
Family memory: the requirement of its smallest useful model; the child then compares available memory to
each model's requirement (catalogue « memoire_go ») before loading it and responds 503 « memoire » otherwise.
"""

from __future__ import annotations

import atexit
import json
import os
import sys
from typing import Any

from pli.gen.supervisor import KEEP_RULES, GB, Family, Supervisor, read_disk_read
from pli import compat_keys

NAMES = ("audio", "image", "video")


def active() -> bool:
    return os.environ.get("PLI_GEN") == "1"


def families_from(data: dict[str, Any]) -> dict[str, Family]:
    data = compat_keys.english(data, warn=False)
    raw = data.get("families")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("PLI_GEN_CONFIG: « familles » key missing or empty")
    families: dict[str, Family] = {}
    for name, c in raw.items():
        if name not in NAMES:
            raise ValueError(f"PLI_GEN_CONFIG: unknown family « {name} » (expected: {', '.join(NAMES)})")
        if not isinstance(c.get("argv"), list) or not c["argv"] or not isinstance(c.get("port"), int):
            raise ValueError(f"PLI_GEN_CONFIG: « {name} » requires « argv » (list) and « port » (integer)")
        argv = [sys.executable if a == "{python}" else str(a) for a in c["argv"]]
        nbytes = int(c["memory_bytes"]) if "memory_bytes" in c else int(float(c.get("memory_gb", 0)) * GB)
        # PLI 7.8.0: English keys; the French names of 7.7 are still read (PLI_GEN_CONFIG files written before)
        extra = {field: c[k] for field, keys in (("unload_delay_s", ("unload_delay_s",)),
                                                 ("health_delay_s", ("health_delay_s", "sante_delai_s")),
                                                 ("relay_delay_s", ("relay_delay_s", "relais_delai_s")),
                                                 ("watch_swap", ("watch_swap", "surveiller_echange")))
                 for k in keys[:1] + tuple(x for x in keys[1:] if keys[0] not in c) if k in c}
        if "unload_delay_s" in extra:
            extra["unload_delay_s"] = float(extra["unload_delay_s"])
        if "reserve_gb" in c:
            extra["reserve_bytes"] = int(float(c["reserve_gb"]) * GB)
        keep = c.get("keep", c.get("garde"))     # PLI 7.2 (R4); « garde », its 7.7 name, still read
        if keep is not None:
            if keep not in KEEP_RULES:
                raise ValueError(f"PLI_GEN_CONFIG: « {name}.keep » must be one of {', '.join(KEEP_RULES)}")
            extra["keep_rule"] = keep
        if "stages" in c:
            if not isinstance(c["stages"], int) or isinstance(c["stages"], bool) or c["stages"] < 1:
                raise ValueError(f"PLI_GEN_CONFIG: « {name}.etages » must be an integer of 1 or more")
            extra["stages"] = c["stages"]
        removed = c.get("env_removed", c.get("env_retire"))   # « env_retire », its 7.7 name, still read
        if removed is not None:
            if not isinstance(removed, list) or not all(isinstance(x, str) and x for x in removed):
                raise ValueError(f"PLI_GEN_CONFIG: « {name}.env_removed » must be a list of variable names")
            extra["env_removed"] = tuple(removed)
        families[name] = Family(name=name, argv=argv, port=c["port"], memory_bytes=nbytes, **extra)
    return families


def check_private_catalogs(families: dict[str, Family], environ=os.environ) -> dict[str, list[str]]:
    """At startup: reads PLI_GEN_CATALOGUE_PRIVE (gen/private_catalog.py) and refuses a name already public.

    Public catalogues are those received by child processes (« --catalogue CHEMIN » in their argv). The child redoes the
    same merge at its launch; this control makes startup fail rather than the first request. Returns
    private names by family (log)."""

    from pli.gen import private_catalog

    listing = private_catalog.paths(environ)
    if not listing:
        return {}
    privees = private_catalog.read(listing)
    names: dict[str, list[str]] = {}
    for family, entries in privees.items():
        if not entries:
            continue
        names[family] = sorted(entries)
        fam = families.get(family)
        if fam is None:
            print(f"[gen] {private_catalog.ENV}: private LoRA {family} without configured family {family}: "
                  f"{', '.join(sorted(entries))}", file=sys.stderr, flush=True)
            continue
        cat_path = compat_keys.argv_value(fam.argv, "--catalog")
        if cat_path is not None:
            with open(cat_path, encoding="utf-8") as f:
                public = compat_keys.english(json.load(f), "catalog")
            private_catalog.merge(public, family, environ)      # ValueError on a name already public
    return names


def supervisor_from_env(**surcharges: Any) -> Supervisor:
    path = os.environ.get("PLI_GEN_CONFIG", "")
    if not path:
        raise ValueError("PLI_GEN=1 requires PLI_GEN_CONFIG (path to the families JSON file)")
    with open(path, encoding="utf-8") as f:
        data = compat_keys.english(json.load(f), path)
    reserve = None
    if "PLI_GEN_RESERVE_GO" not in os.environ and "reserve_gb" in data:
        reserve = int(float(data["reserve_gb"]) * GB)
    extra_sup = {}
    if "swap_threshold_mb" in data:          # tolerated swap increase before stopping a child (default 64 Mo)
        extra_sup["swap_threshold_bytes"] = int(float(data["swap_threshold_mb"]) * 1024 * 1024)
    if "swap_available_min_gb" in data:     # swap only stops a child if available memory is also below this threshold
        extra_sup["swap_available_min_bytes"] = int(float(data["swap_available_min_gb"]) * GB)
    if "video_parallel_general" in data:
        n = int(data["video_parallel_general"])
        if n < 1:
            raise ValueError("PLI_GEN_CONFIG: « video_parallele_general » must be at least 1")
        extra_sup["video_parallel"] = n
    for keys, name in ((("video_voice_reserve", "video_reserve_voix"), "voice_reserve"),
                       (("video_pause_voice", "video_pause_voix"), "pause_voice")):   # 7.7 names still read
        key = next((k for k in keys if k in data), None)
        if key is not None:
            if not isinstance(data[key], bool):
                raise ValueError(f"PLI_GEN_CONFIG: \"{key}\" must be true or false")
            extra_sup[name] = data[key]
    if "video_voice_reserve_gb" in data:
        extra_sup["voice_reserve_bytes"] = int(float(data["video_voice_reserve_gb"]) * GB)
    if "video_memory_wait_s" in data:
        extra_sup["memory_wait_s"] = float(data["video_memory_wait_s"])
    # PLI 5.6.4: room asked of the bench queue when a child lacks memory (file read by the queue's probe); in this
    # file rather than as PLI_* variables, which would change the checkpoint key
    if data.get("room_file"):
        if not isinstance(data["room_file"], str):
            raise ValueError("PLI_GEN_CONFIG: « place_fichier »: path of the room request file")
        extra_sup["room_file"] = data["room_file"]
    if "room_wait_s" in data:
        extra_sup["room_wait_s"] = float(data["room_wait_s"])
    # PLI 7.2 (R4): the keeping rule of the general model; « toujours » (default) forbids its set-aside under pressure
    if "keep_general" in data:
        if data["keep_general"] not in ("toujours", "selon_memoire"):
            raise ValueError("PLI_GEN_CONFIG: « garde_general » must be « toujours » or « selon_memoire »")
        extra_sup["keep_general"] = data["keep_general"]
    # PLI 6.1.2: the general model set aside under memory pressure (gen/supervisor.py, header)
    if "set_aside_pressure" in data:
        if not isinstance(data["set_aside_pressure"], bool):
            raise ValueError("PLI_GEN_CONFIG: « pression_mise_de_cote » must be true or false")
        extra_sup["pressure"] = data["set_aside_pressure"]
    if "swap_pressure_mb" in data:
        v = float(data["swap_pressure_mb"])
        if v <= 0:
            raise ValueError("PLI_GEN_CONFIG: « pression_echange_mo » must be a positive number of MB")
        extra_sup["swap_pressure_bytes"] = int(v * 1024 * 1024)
    for keys, name in ((("pressure_slice_s", "pression_tranche_s"), "pression_slice_s"),
                       (("pressure_slice_max_s", "pression_tranche_max_s"), "pression_slice_max_s")):
        key = next((k for k in keys if k in data), None)
        if key is not None:
            v = float(data[key])
            if v <= 0:
                raise ValueError(f"PLI_GEN_CONFIG: « {key} » must be a positive number of seconds")
            extra_sup[name] = v
    families = families_from(data)
    extra_sup["disk_read"] = read_disk_read(data.get("disk_read"))
    extra_sup["disk_read_file"] = path
    # « catalogue_prive » key (path or list): passed to child processes only, via PLI_GEN_CATALOGUE_PRIVE in their
    # environment. The server does not receive it as a variable: an extra PLI_* in its environment would change
    # the settings fingerprint of the checkpoint key (pli/code_key.py), and checkpoints would no longer resume.
    env_fils = {}
    cp = data.get("private_catalog")
    if cp:
        listing = [cp] if isinstance(cp, str) else cp
        if not isinstance(listing, list) or not all(isinstance(x, str) and x for x in listing):
            raise ValueError("PLI_GEN_CONFIG: « catalogue_prive »: a TOML file path or a list of them")
        if os.environ.get("PLI_GEN_CATALOGUE_PRIVE"):
            raise ValueError("PLI_GEN_CONFIG: \"catalogue_prive\" and the variable PLI_GEN_CATALOGUE_PRIVE: only one of the two")
        env_fils["PLI_GEN_CATALOGUE_PRIVE"] = os.pathsep.join(os.path.expanduser(x) for x in listing)
    if env_fils:
        extra_sup["env"] = env_fils
    prives = check_private_catalogs(families, {**os.environ, **env_fils})
    if prives:
        print("[gen] Private LoRAs (PLI_GEN_CATALOGUE_PRIVE) : "
              + " ; ".join(f"{f} {len(n)}" for f, n in sorted(prives.items())), file=sys.stderr, flush=True)
    supervisor = Supervisor(families, reserve_bytes=reserve, **{**extra_sup, **surcharges})   # PLI 5.7: the service's callbacks
    atexit.register(supervisor.stop)              # safety net: exit without going through cli.py's finally
    return supervisor
