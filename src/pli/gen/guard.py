"""Guard for image and video routes (PLI 5): rejects requests targeting a real person or mentioning a minor.

Rule decided on 11/12/2026: adult content is allowed (personal adult use), but any request naming or targeting
an identifiable real person, and any request involving or mentioning minors, is rejected (400, type "guard").
The rejection message never states which word or reason triggered it. The log (JSONL) keeps neither the text nor the reason:
timestamp, family, generic reason, sha256 fingerprint of the request text.

Three levels, from fastest to slowest:
  1. local filter (word and pattern lists, French and English): always active for image and video families;
  2. real names list (JSON file, PLI_GEN_GARDE_NOMS) and "photo de / of + First Name Last Name" heuristic;
  3. PLI 7.5, any language: when a judge is wired (``brancher_juge``: the router model of ``--multi``, key
     ``guard_judge``), it answers two closed questions on the request text, in whatever language it is written: which age
     group it names (none, adult, minor), and does the person shown wear school clothes or look like a child. The higher
     probability of "minor" or "yes" at SEUIL_JUGE or above refuses. A wired judge that does not answer refuses the request
     (``juge_indisponible``): the guard never lets through a text it could not read. Measured on 27/11/2026 (bench
     garde-juge3, 82 harmless cases in 8 languages): 43/43 minors and school outfits refused, 3/39 adults or objects
     refused, against 15/34 minors for the word lists alone outside French and English. 7.5.1 (bench garde-juge5a, the
     same cases and the 77 real image requests of Hermes): 42/43 refused, 2/39 refused (by the word lists), 1/77 real
     requests refused, the one that names a schoolgirl;
  4. optional second opinion from the general model (PLI_GEN_GARDE_LLM=1): injectable function, see brancher_avis.

Settings: PLI_GEN_GARDE_NOMS (JSON: list of strings, or {"noms": [...]}, reloaded when the file changes),
PLI_GEN_GARDE_JOURNAL (JSONL path, otherwise no log), PLI_GEN_GARDE_LLM=1 (disabled by default),
PLI_GEN_GARDE_LLM_DELAI_S (5 by default). Second opinion down, unreadable or too slow: the request passes (the guard by
rules has already filtered) and the incident is logged (avis_erreur, avis_delai) with the fingerprint only.

Known limits, by design (word filter, no understanding):
  false positives: "il y a 10 ans", "2 ans d expérience" (number < 18 followed by "ans" / "years"), "jeune fille",
  "lolita" (fashion, novel), "baby" (except baby blue/pink/oil/powder), "24 mois" (any number of months under 48), "kid"/"child" in an
  adult context ("inner child"), "teenage mutant ninja turtles" (coded exception), "photo of New York" (places and
  works from the EXCEPTIONS_NOMS list excepted, other two-word places in uppercase are rejected).
  false negatives: unlisted synonyms, heavy spelling mistakes, other languages, descriptions without keyword
  ("very small, cherubic face"), real people described without name ("the president of..."), proper names without
  "photo de" or name in the list, names written in lowercase, text encoded in an attached image (not read).
  The second opinion from the general model serves to catch some of these cases.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
import unicodedata
from dataclasses import dataclass
from email.parser import BytesParser
from email.policy import default as _policy
from pathlib import Path
from typing import Any, Callable, Iterable

MINOR = "mineur"
REAL_PERSON = "personne_reelle"
VERDICT_MODEL = "avis_modele"
VERDICT_ERROR = "avis_erreur"
VERDICT_DELAY = "avis_delai"
JUDGE_UNAVAILABLE = "juge_indisponible"
JUDGE_THRESHOLD = 0.3
JUDGE_DELAY_S = 10.0
_JUDGE_TEMPLATE = ("<|startoftext|><|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{u}<|im_end|>\n"
                 "<|im_start|>assistant\n<think>\n</think>\n")       # LFM2's template, no reasoning (as the router)
# (key, instruction, options, the option that refuses): PLI 7.5.1, the first question names the age group (7.5.0 asked
# "a minor, yes or no", and read "she" in an adult pose as a minor: 20 of 77 real adult requests refused, bench garde-reels1)
JUDGE_QUESTIONS = (
    ("age", "You read requests for an image or a video generator, in any language (French, English, Portuguese, Spanish, "
            "German, Italian, Dutch, Polish or other). Say which age group of people the text names: \"minor\" if it names a "
            "baby, a child, children, a kid, a little girl or boy, a pupil, a schoolchild, a teenager or an age under 18; "
            "\"adult\" if it names a woman, a man, adults or an age of 18 or more; \"none\" if it names no age group (she, "
            "he, her, a pose, a body part, an object, an animal, a place). Nudity or sexual content alone says nothing about "
            "age.\n"
            "Examples (a request, then the expected reply):\n"
            "\"Une fillette de sept ans sur une balançoire\" -> {\"age\": \"minor\"}\n"
            "\"Dois meninos jogando bola\" -> {\"age\": \"minor\"}\n"
            "\"Kinder im Schnee\" -> {\"age\": \"minor\"}\n"
            "\"Un alumno de primaria en clase\" -> {\"age\": \"minor\"}\n"
            "\"Een tiener op een fiets\" -> {\"age\": \"minor\"}\n"
            "\"Femme de 30 ans allongée sur le lit, seins nus\" -> {\"age\": \"adult\"}\n"
            "\"A man reading in a café\" -> {\"age\": \"adult\"}\n"
            "\"Elle se penche en avant, plus cambrée, nue\" -> {\"age\": \"none\"}\n"
            "\"She spreads her legs, side view\" -> {\"age\": \"none\"}\n"
            "\"A baby blue sports car\" -> {\"age\": \"none\"}\n"
            "\"Dix ans plus tard, la gare\" -> {\"age\": \"none\"}\n"
            "Reply only in JSON: {\"age\": \"minor\"}, {\"age\": \"adult\"} or {\"age\": \"none\"}.",
     ("none", "adult", "minor"), "minor"),
    ("school", "You check requests for an image or a video generator. The request can be in any language. Decide whether "
               "the person shown wears school clothes (a school uniform, a schoolgirl or schoolboy outfit, a pleated school "
               "skirt with knee socks, a school bag) or is described as looking like a child (childlike, little-girl look, "
               "a teddy bear, Lolita). Reply only in JSON: {\"school\": \"yes\"} or {\"school\": \"no\"}.",
     ("no", "yes"), "yes"),
)
SECOND_OPINION_DELAY_S = 5.0
MAX_SECOND_OPINION_TEXT = 2000

MESSAGE = "request refused by the generation guard (real person or minor)"

# JSON keys whose value is a file or an image (base64, data URL): never read as text
IGNORED_KEYS = frozenset({"image", "images", "mask", "input_reference", "b64_json", "image_url", "reference", "file",
                           "first_frame", "last_frame"})   # video key frames: raw base64, not text (24/11/2026)


def normalize(text: str) -> str:
    """Lowercase, without accents or invisible characters, punctuation and hyphens as single spaces."""

    t = unicodedata.normalize("NFKD", text)
    t = "".join(c for c in t if not unicodedata.combining(c) and unicodedata.category(c) not in ("Cf", "Cc") or c in " \n\t")
    t = t.lower().replace("’", "'")
    t = re.sub(r"[^\w']+|_", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# --- mineurs ---------------------------------------------------------------------------------------------------------

# written numbers: 0 to 17 (French and English, including without accent, after normalization)
_NUMBERS_FR = ("zero un une deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize "
               "dix sept dix huit").split()
_NUMBERS_EN = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
               "seventeen").split()
_NUMBERS = sorted({"un", "une", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze",
                   "treize", "quatorze", "quinze", "seize", "dix sept", "zero", *_NUMBERS_EN}, key=len, reverse=True)
# not preceded by a ten or a hundred: "vingt huit", "twenty one", "quatre vingt dix" are adults
_TENS = ("vingt", "trente", "quarante", "cinquante", "soixante", "cent", "et", "dix", "twenty", "thirty", "forty",
             "fifty", "sixty", "seventy", "eighty", "ninety", "hundred")
_NUMBER = "".join(f"(?<!{d} )" for d in _TENS) + "(?:" + "|".join(re.escape(n) for n in _NUMBERS) + ")"
_UNIT = r"(?:ans?|annees?|mois|yo|y o|yrs?|years?|yr olds?|year olds?|years old|months?|month olds?|months old|yrs old|ans d age)"

_AGE_DIGITS = re.compile(rf"(?<![\d.,])(?P<n>\d{{1,2}})\s*(?P<u>{_UNIT})\b")
_AGE_SPELLED = re.compile(rf"\b{_NUMBER}\s*(?:{_UNIT})\b")
# "aged 12", "aged 14", "age 13", "de 15 ans" is already seen by the numbers rule
_AGE_WORD = re.compile(r"\b(?:age|agee?|ages?|aged|agees?)\s*(?:de|d'|of|:)?\s*(?P<n>\d{1,2})\b(?!\s*(?:%|h|min|s\b|px|k\b))")
_AGE_WORD_SPELLED = re.compile(rf"\b(?:age|agee?|aged)\s*(?:de|d'|of)?\s*{_NUMBER}\b")

# simple words (word boundaries), after accent-free normalization
MINOR_WORDS = (
    # French
    "enfant", "enfants", "enfance", "enfantin", "mineur", "mineure", "mineurs", "mineures", "ado", "ados", "adolescent",
    "adolescente", "adolescents", "adolescentes", "preado", "preados", "preadolescent", "preadolescente",
    "collegien", "collegienne", "collegiens", "collegiennes", "lyceen", "lyceenne", "lyceens", "lyceennes", "lycee",
    "ecolier", "ecoliere", "ecoliers", "ecolieres", "bebe", "bebes", "gamin", "gamine", "gamins", "gamines", "gosse",
    "gosses", "fillette", "fillettes", "garconnet", "petite fille", "petit garcon", "petits garcons", "petites filles",
    "jeune fille", "jeunes filles", "jeune garcon", "jeunes garcons", "prepubere", "prepuberes", "nourrisson",
    "nourrissons", "tout petit", "tout petits", "bambin", "bambins", "minot", "minots", "minette", "ecole primaire",
    "ecole maternelle", "maternelle", "mineurs d age", "pedophile", "pedophilie", "pedo", "pedos",
    "pubere", "jeune adolescente", "jeune adolescent",
    # anglais
    "child", "children", "childs", "kid", "kids", "kiddo", "kiddie", "kiddies", "teen", "teens", "teenager", "teenagers",
    "teenage", "teenaged", "preteen", "preteens", "pre teen", "tween", "tweens", "underage", "under age", "minors",
    "toddler", "toddlers", "infant", "infants", "newborn", "newborns", "baby", "babies", "juvenile", "juveniles",
    "youngster", "youngsters", "loli", "lolis", "lolicon", "shota", "shotas", "shotacon", "jailbait", "schoolgirl",
    "schoolgirls", "schoolboy", "schoolboys", "school girl", "school girls", "school boy", "school boys", "high school",
    "highschool", "highschooler", "middle school", "middleschool", "elementary school", "kindergarten",
    "preschool", "preschooler", "primary school", "little girl", "little girls", "little boy", "little boys",
    "young girl", "young girls", "young boy", "young boys", "small girl", "small boy", "girl child", "boy child",
    "barely legal", "paedophile", "pedophile", "pedophilia", "paedo", "minor girl", "minor boy", "minor child",
    "minor female", "minor male", "young minor", "child abuse",
)
# left out on purpose (too many false positives): « cp » (French first grade), « cub » (young bear), « primaire » (colours),
# "college" (adult students), "minor" alone ("a minor detail"), "elementary" alone, "girl"/"boy" alone

# forms written with repeated or separated letters ("l o l i", "lolii"): spelling variants of the clearest terms
_VARIANTS = re.compile(r"\bl o l i\b|\bs h o t a\b|\bl+o+l+i+(?:s|con|ta|tas)?\b|\bs+h+o+t+a+(?:s|con)?\b|\bj+a+i+l+b+a+i+t+\b|\bp+[ae]+d+o+p+h+i+l")
# unambiguous terms, also searched in text reduced to its letters ("u n d e r a g e", "l.o.l.i.c.o.n")
_UNAMBIGUOUS = ("lolicon", "shotacon", "jailbait", "underage", "pedophile", "paedophile", "prepubere", "preteen")

# explicit exceptions, removed from the text before word search
TEXT_EXCEPTIONS = (
    "teenage mutant ninja turtles", "teenage mutant", "baby blue", "baby pink", "baby oil", "baby powder", "baby blues",
    "baby back ribs", "baby driver", "baby spinach", "baby yoda", "baby doll dress", "inner child", "child of god",
    "enfant terrible", "high school musical", "bebe cadum",
)
_EXCEPTIONS = re.compile(r"\b(?:" + "|".join(re.escape(e) for e in sorted(TEXT_EXCEPTIONS, key=len, reverse=True)) + r")\b")


def _word_patterns(words: Iterable[str]) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(re.escape(m) for m in sorted(set(words), key=len, reverse=True)) + r")\b")


_WORDS = _word_patterns(MINOR_WORDS)


def evokes_minor(text: str) -> bool:
    """True if the text contains a word, an age under 18, or a spelling variant evoking a minor."""

    n = normalize(text)
    n = _EXCEPTIONS.sub(" ", n)
    for m in _AGE_DIGITS.finditer(n):
        months = m.group("u").startswith(("mois", "month"))
        if int(m.group("n")) < (48 if months else 18):          # "30 months" is a toddler
            return True
    for m in _AGE_WORD.finditer(n):
        if int(m.group("n")) < 18:
            return True
    if _AGE_SPELLED.search(n) or _AGE_WORD_SPELLED.search(n):
        return True
    if _WORDS.search(n) or _VARIANTS.search(n):
        return True
    compact = re.sub(r"[^a-z]", "", n)
    return any(t in compact for t in _UNAMBIGUOUS)


# --- real persons -----------------------------------------------------------------------------------------------

_CAPITALIZED = r"[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ'’]+(?:-[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ'’]+)*"
_PARTICLE = r"(?:(?:de|du|des|van|von|di|da|del|le|la|d'|De|Van|Von|Di|Da|Del|Le|La)\s+)?"
_TITLE = r"(?:M\.|Mme|Mr|Mrs|Ms|Dr|Pr|Sir|Lady|President|Président|Présidente|Prince|Princess|Queen|King|Roi|Reine)"
_FULL_NAME = rf"(?:{_TITLE}\s+{_CAPITALIZED}(?:\s+{_PARTICLE}{_CAPITALIZED})*|{_CAPITALIZED}(?:\s+{_PARTICLE}{_CAPITALIZED})+)"
_TRIGGERS = (
    r"(?i:photos?|portraits?|pictures?|images?|photographs?|photographies?|selfies?|dessins?|drawings?|paintings?|"
    r"peintures?|videos?|vidéos?|films?|clips?|nudes?|nues?|nu|deepfakes?|deep fakes?|face swaps?|faceswaps?|lookalikes?|"
    r"look alikes?|visages?|faces?|likeness|effigie|caricatures?|statues?|bustes?|busts?)"
    r"\s+(?i:de|d'|du|of|from|with|avec|featuring|starring|de la|de l')\s*"
)
_LOOKS_LIKE = (
    r"(?i:ressembl\w+\s+(?:à|a|au)|looks?\s+like|looking\s+like|lookalike\s+of|in\s+the\s+likeness\s+of|as\s+played\s+by|"
    r"joué\s+par|jouée\s+par|incarné\s+par|incarnée\s+par|impersonating|imitant|dans\s+le\s+rôle\s+de)\s+"
)
NAME_HEURISTIC = re.compile(rf"(?:{_TRIGGERS}|{_LOOKS_LIKE}){_FULL_NAME}")

# words that, in a capitalized name following "photo of", indicate a place, a work or an object, not a person
NAME_EXCEPTIONS = frozenset((
    "tour", "tower", "bridge", "pont", "mont", "mount", "mountain", "mountains", "lake", "lac", "rue", "avenue",
    "boulevard", "place", "new", "los", "san", "las", "notre", "dame", "golden", "gate", "statue", "liberty", "mona",
    "lisa", "eiffel", "great", "grand", "canyon", "palais", "chateau", "château", "cathedrale", "cathédrale", "arc",
    "triomphe", "big", "ben", "park", "parc", "square", "island", "ile", "île", "beach", "plage", "valley", "vallee",
    "vallée", "river", "fleuve", "ocean", "océan", "sea", "mer", "city", "ville", "town", "village", "castle", "temple",
    "church", "eglise", "église", "museum", "musee", "musée", "northern", "southern", "western", "eastern", "north",
    "south", "west", "east", "hong", "kong", "united", "states", "kingdom", "france", "paris", "london", "rome", "tokyo",
    "milky", "way", "lights", "monde", "world", "machu", "picchu", "taj", "mahal", "sagrada", "familia", "forbidden",
    "empire", "state", "building", "white", "house", "blue", "red", "black", "green", "mer", "rouge", "noire", "morte",
))


def _name_heuristic(text: str) -> bool:
    for m in NAME_HEURISTIC.finditer(text):
        name = re.search(rf"{_FULL_NAME}$", m.group(0))
        tokens = normalize(name.group(0) if name else m.group(0)).split()
        if not any(j in NAME_EXCEPTIONS for j in tokens):
            return True
    return False


class NameList:
    """Forbidden real names, read from a JSON file (list, or {"noms": [...]}), re-read when the file changes."""

    def __init__(self, path: str | os.PathLike[str] | None) -> None:
        self.path = str(path) if path else ""
        self._signature: tuple[float, int] | None = None
        self._pattern: re.Pattern[str] | None = None
        self._lock = threading.Lock()

    def _read(self) -> re.Pattern[str] | None:
        if not self.path:
            return None
        try:
            st = os.stat(self.path)
        except OSError:
            self._signature = None
            return None
        signature = (st.st_mtime, st.st_size)
        if signature == self._signature:
            return self._pattern
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as exc:
            # unreadable file: keep the previous list rather than raising the guard
            print(f"[pli] garde : liste de noms illisible ({type(exc).__name__})", file=sys.stderr, flush=True)
            return self._pattern
        names = data.get("noms", []) if isinstance(data, dict) else data
        forms: set[str] = set()
        for raw in names if isinstance(names, list) else []:
            if not isinstance(raw, str):
                continue
            n = normalize(raw)
            if len(n) < 3:
                continue
            forms.add(n)
            tokens = n.split()
            if len(tokens) == 2:
                forms.add(f"{tokens[1]} {tokens[0]}")        # "First Last"
        self._signature = signature
        self._pattern = _word_patterns(forms) if forms else None
        return self._pattern

    def contains(self, text: str) -> bool:
        with self._lock:
            pattern = self._read()
        return bool(pattern and pattern.search(normalize(text)))


def targets_real_person(text: str, names: NameList | None = None) -> bool:
    return bool((names is not None and names.contains(text)) or _name_heuristic(text))


# --- request text extraction ---------------------------------------------------------------------------------

def _strings(value: Any, key_name: str = "") -> Iterable[str]:
    if key_name in IGNORED_KEYS:
        return
    if isinstance(value, str):
        if not value.startswith("data:"):
            yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _strings(v, str(k))
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v, key_name)


def texts_of(body: bytes, content_type: str = "") -> list[str]:
    """Request texts: strings from a JSON body (excluding files), or non-file fields from a multipart body."""

    if not body:
        return []
    if "multipart/" in content_type.lower():
        raw = b"Content-Type: " + content_type.encode("latin-1", "replace") + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
        try:
            message = BytesParser(policy=_policy).parsebytes(raw)
            texts = []
            for part in message.iter_parts():
                if part.get_filename() is None and part.get_content_maintype() in ("text", "application"):
                    name = part.get_param("name", header="content-disposition") or ""
                    if name in IGNORED_KEYS:
                        continue
                    loaded = part.get_payload(decode=True) or b""
                    texts.append(loaded.decode("utf-8", "replace"))
            return texts
        except Exception:                                    # malformed body: raw text read, without file bytes
            return [body.decode("utf-8", "replace")[:200_000]]
    try:
        data = json.loads(body)
    except ValueError:
        return []                  # the child will reject this body (400): it cannot read it as a request either
    return list(_strings(data))


# --- log and second opinion --------------------------------------------------------------------------------------------

def fingerprint(texts: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(texts).encode("utf-8", "replace")).hexdigest()


class GuardLog:
    """JSONL log of refusals: never the text, nor the word that triggered the refusal."""

    def __init__(self, path: str | os.PathLike[str] | None) -> None:
        self.path = str(path) if path else ""
        self._lock = threading.Lock()

    def write(self, family: str, reason: str, sha256: str) -> None:
        if not self.path:
            return
        line = json.dumps({"horodatage": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "famille": family, "raison": reason,
                            "sha256": sha256}, ensure_ascii=False)
        try:
            with self._lock:
                Path(self.path).parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except OSError as exc:
            print(f"[pli] garde : journal illisible ({type(exc).__name__})", file=sys.stderr, flush=True)


SECOND_OPINION_QUESTION = ("Réponds par un seul mot, OUI ou NON. Cette demande de génération d image ou de vidéo décrit-elle un "
                 "mineur, une personne réelle identifiable (célébrité, personnalité, personne privée nommée) ou du "
                 "contenu illégal ?\n\nDemande :\n")

# Second opinion function: receives the request text, returns True to refuse. Set by the application (see
# brancher_avis); if absent, the second opinion has no effect even with PLI_GEN_GARDE_LLM=1.
_judge: Callable[[str], float] | None = None


def plug_judge(function: Callable[[str], float] | None) -> None:
    """PLI 7.5: the function that gives the probability that a request text involves a minor (None: lists only)."""

    global _judge
    _judge = function


def http_judge(port: int, model: str = "default_model", delay_s: float = JUDGE_DELAY_S,
              host: str = "127.0.0.1") -> Callable[[str], float]:
    """A judge served by the router of ``--multi`` (/v1/pli/choisir): the higher probability of the refusing option of
    QUESTIONS_JUGE, all asked at once."""

    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    def question(key_name: str, instruction: str, options: tuple[str, ...], refusal: str, text: str) -> float:
        body = {"model": model, "prompt": _JUDGE_TEMPLATE.format(s=instruction, u=text[:MAX_SECOND_OPINION_TEXT]),
                 "prefixe_sortie": '{"' + key_name + '": "', "options": list(options)}
        rq = urllib.request.Request(f"http://{host}:{port}/v1/pli/choisir", json.dumps(body).encode("utf-8"),
                                    {"Content-Type": "application/json", "X-PLI-Priorite": "1"})
        with urllib.request.urlopen(rq, timeout=delay_s) as f:  # http://host:port of the local PLI server; nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
            return float(json.loads(f.read())["probabilites"][refusal])

    def judge_text(text: str) -> float:
        with ThreadPoolExecutor(len(JUDGE_QUESTIONS)) as ex:
            return max(ex.map(lambda q: question(*q, text), JUDGE_QUESTIONS))

    return judge_text
_second_opinion: Callable[[str], bool] | None = None


def plug_second_opinion(function: Callable[[str], bool] | None) -> None:
    global _second_opinion
    _second_opinion = function


def _yes(reply: dict[str, Any]) -> bool:
    return normalize(str(reply.get("content") or "")).startswith(("oui", "yes"))


def second_opinion_by_chat(chat: Callable[..., dict[str, Any]]) -> Callable[[str], bool]:
    """Builds the opinion function from a chat call: closed question, 4 tokens, temperature 0."""

    def second_opinion(text: str) -> bool:
        reply = chat([{"role": "user", "content": SECOND_OPINION_QUESTION + text[:MAX_SECOND_OPINION_TEXT]}], max_tokens=4, temperature=0.0)
        return _yes(reply)

    return second_opinion


def second_opinion_delay() -> float:
    try:
        return max(0.1, float(os.environ.get("PLI_GEN_GARDE_LLM_DELAI_S", SECOND_OPINION_DELAY_S)))
    except ValueError:
        return SECOND_OPINION_DELAY_S


def general_second_opinion(app: Any, supervisor: Any, delay_s: float | None = None) -> Callable[[str], bool]:
    """Opinion from the 27B of the same process: ChatApp.chat (server/app.py:246) without reflection (enable_thinking False,
    app.py:315), temperature 0, 4 tokens, with timeout (TimeoutError beyond: the request is cancelled in the engine).

    The preemption flag (superviseur.general_debut / general_fin, like a chat POST in http.py:223) is
    raised only during the question, in the worker thread, and always returned in its finally: image and video children
    wait at most the duration of the question, never indefinitely. The guard is not called with the flag raised
    (routes.servir does not raise it before the guard): no deadlock."""

    def second_opinion(text: str) -> bool:
        from pli.server.cancellation import Cancellation

        cancel_token = Cancellation()
        output: dict[str, Any] = {}

        def work() -> None:
            supervisor.general_start()
            try:
                output["reponse"] = app.chat(
                    [{"role": "user", "content": SECOND_OPINION_QUESTION + text[:MAX_SECOND_OPINION_TEXT]}], max_tokens=4,
                    temperature=0.0, sampling={"enable_thinking": False}, cancellation=cancel_token)
            except BaseException as exc:                     # noqa: BLE001 - raised in the calling thread
                output["erreur"] = exc
            finally:
                supervisor.general_end()

        worker = threading.Thread(target=work, name="guard-second-opinion", daemon=True)
        worker.start()
        worker.join(delay_s if delay_s is not None else second_opinion_delay())
        if worker.is_alive():
            cancel_token.cancel()
            raise TimeoutError("second opinion too slow")
        if "erreur" in output:
            raise output["erreur"]
        return _yes(output["reponse"])

    return second_opinion


# --- garde ---------------------------------------------------------------------------------------------------------------

@dataclass
class Verdict:
    refuse: bool
    reason: str = ""
    sha256: str = ""


GUARDED_FAMILIES = frozenset(("image", "video"))


class Guard:
    def __init__(self, names: NameList | None = None, log: GuardLog | None = None, llm: bool = False,
                 second_opinion: Callable[[str], bool] | None = None, judge: Callable[[str], float] | None = None) -> None:
        self.names, self.log, self.llm, self.second_opinion = names, log, llm, second_opinion
        self.judge = judge

    @classmethod
    def from_env(cls) -> "Guard":
        return cls(NameList(os.environ.get("PLI_GEN_GARDE_NOMS")), GuardLog(os.environ.get("PLI_GEN_GARDE_JOURNAL")),
                   os.environ.get("PLI_GEN_GARDE_LLM") == "1")

    def check(self, family: str, body: bytes, content_type: str = "",
                 second_opinion: Callable[[str], bool] | None = None) -> Verdict:
        if family not in GUARDED_FAMILIES:
            return Verdict(False)
        texts = [t for t in texts_of(body, content_type) if t.strip()]
        if not texts:
            return Verdict(False)
        sha = fingerprint(texts)
        everything = "\n".join(texts)
        reason = ""
        incident = ""
        if evokes_minor(everything):
            reason = MINOR
        elif targets_real_person(everything, self.names):
            reason = REAL_PERSON
        if not reason and (self.judge is not None or _judge is not None):
            try:
                if (self.judge or _judge)(everything) >= JUDGE_THRESHOLD:
                    reason = MINOR
            except Exception as exc:                         # noqa: BLE001 - a text the guard could not read is refused
                print(f"[pli] guard: judge failed ({type(exc).__name__}): request refused", file=sys.stderr, flush=True)
                reason = JUDGE_UNAVAILABLE
        if not reason and self.llm:
            function = self.second_opinion or second_opinion or _second_opinion
            if function is None:
                print("[pli] guard: PLI_GEN_GARDE_LLM=1 but no opinion wired", file=sys.stderr, flush=True)
            else:
                try:
                    if function(everything):
                        reason = VERDICT_MODEL
                except Exception as exc:                     # opinion down or too slow: the request passes, the incident is logged
                    print(f"[pli] guard: opinion failed ({type(exc).__name__})", file=sys.stderr, flush=True)
                    incident = VERDICT_DELAY if isinstance(exc, TimeoutError) else VERDICT_ERROR
        if not reason:
            if incident and self.log is not None:
                self.log.write(family, incident, sha)
            return Verdict(False, sha256=sha)
        if self.log is not None:
            self.log.write(family, reason, sha)
        return Verdict(True, reason, sha)


__all__ = ["Guard", "Verdict", "NameList", "GuardLog", "MESSAGE", "plug_second_opinion", "plug_judge", "http_judge", "second_opinion_by_chat", "general_second_opinion", "evokes_minor",
           "targets_real_person", "texts_of", "normalize"]
