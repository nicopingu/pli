"""Le gabarit Qwen4-35B-A3B (llama.cpp b12969) rendu par PLI : réflexion coupée, efforts, rôle tool, appel d'outil,
découpe de la réflexion compacte, et l'effort « off » des requêtes."""
import shutil, sys, tempfile
from pathlib import Path
from pli.families.tokenizer import load_tokenizer
from pli.server.text import render_prompt_ids, split_thinking
from pli.server.request_options import thinking_fields, effort_levels

src, jinja = Path(sys.argv[1]), Path(sys.argv[2])
d = Path(tempfile.mkdtemp())
shutil.copytree(src / "tokenizer-compat", d / "tokenizer-compat")
shutil.copy(src / "config.json", d)
for f in ("tokenizer_config.json",):                  # le dossier compat sans gabarit : celui de la racine s'applique
    p = d / "tokenizer-compat" / f
    import json
    c = json.loads(p.read_text()); c.pop("chat_template", None); p.write_text(json.dumps(c))
(d / "tokenizer-compat" / "chat_template.jinja").unlink(missing_ok=True)
shutil.copy(jinja, d / "chat_template.jinja")
tok = load_tokenizer(d)
print("gabarit Qwen4 lu :", "reasoning_effort" in tok.chat_template, "; niveaux :", sorted(effort_levels(tok.chat_template)))
msgs = [{"role": "user", "content": "liste /tmp"},
        {"role": "assistant", "content": "", "reasoning_content": "il faut ls",
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": {"command": "ls /tmp"}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "a.txt"}]
tools = [{"type": "function", "function": {"name": "terminal", "description": "shell",
          "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
def render(**kw):
    return tok.decode(render_prompt_ids(tok, msgs, tools=tools, **kw))
for kw in ({"enable_thinking": False}, {"enable_thinking": True}, {"enable_thinking": True, "reasoning_effort": "low"},
           {"enable_thinking": True, "reasoning_effort": "xhigh"}):
    try:
        t = render(**kw)
        print(kw, "-> fin :", repr(t[-60:]))
    except Exception as e:
        print(kw, "-> ERREUR", type(e).__name__, str(e)[:160])
t = render(enable_thinking=False)
i = t.find("<|im_start|>tool")
print("rôle tool :", repr(t[i:i + 40]) if i >= 0 else "ABSENT")
i = t.find("<|im_start|>assistant")
print("tour assistant :", repr(t[i:i + 160]))
print("découpe compacte :", split_thinking("je réfléchis</think>Voici.", finished=True))
for e in ("off", "none", "medium", "high"):
    try:
        print("requête effort", e, "->", thinking_fields({"reasoning_effort": e}, effort_levels(tok.chat_template)))
    except Exception as x:
        print("requête effort", e, "-> ERREUR", x)
