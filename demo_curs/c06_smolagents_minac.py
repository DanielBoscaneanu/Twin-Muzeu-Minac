# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "smolagents==1.26.0",
#     "litellm==1.110.2",
# ]
# ///
# Versiuni fixate (noiembrie 2026): cu ele s-au obținut ieșirile din prezentarea C06.
# demo_curs/c06_smolagents_minac.py
# Experimentele din prezentarea Curs 06 — Framework-uri agentice: smolagents, pe catalogul MINAC.
#
# Rulare (din folderul twin_muzeu/):
#   uv run demo_curs/c06_smolagents_minac.py schema       # ce generează @tool din docstring (fără LLM)
#   uv run demo_curs/c06_smolagents_minac.py toolcalling  # ToolCallingAgent: pașii, apelurile, tokenii
#   uv run demo_curs/c06_smolagents_minac.py code         # CodeAgent: codul Python generat de model
#   uv run demo_curs/c06_smolagents_minac.py limite       # max_steps atins: ce întoarce run()
#   uv run demo_curs/c06_smolagents_minac.py toate
#
# Experimentele cu LLM folosesc llama3.2:3b local (Ollama pornit, `ollama pull llama3.2:3b`).
# Cu Groq: setați DEMO_MODEL=groq/openai/gpt-oss-120b și GROQ_API_KEY.
# $env:DEMO_MODEL = "groq/openai/gpt-oss-120b"
# Curs 06 — MVMOD.2.1.02 | Universitatea Ovidius Constanța

import json
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")   # diacriticele în terminalul Windows

from smolagents import CodeAgent, LiteLLMModel, ToolCallingAgent, tool
from smolagents.memory import ActionStep
from smolagents.monitoring import LogLevel

ROOT = Path(__file__).resolve().parent.parent
ARTEFACTE = json.loads((ROOT / "date" / "artefacte.json").read_text(encoding="utf-8"))
TIPURI = sorted({a["tip"] for a in ARTEFACTE})

MODEL_ID = os.environ.get("DEMO_MODEL", "ollama_chat/llama3.2:3b")


def model() -> LiteLLMModel:
    """Același agent, alt furnizor: se schimbă doar model_id (convenția LiteLLM)."""
    if MODEL_ID.startswith("ollama"):
        return LiteLLMModel(model_id=MODEL_ID, api_base="http://localhost:11434",
                            temperature=0.1, num_ctx=8192)
    return LiteLLMModel(model_id=MODEL_ID, temperature=0.1)


# ─── tools MINAC: funcții Python obișnuite + @tool ────────────────────────────

def _text(a: dict) -> str:
    return " ".join([a["denumire"], a.get("subtip", ""), a["cultura"], a["provenienta"]]).lower()


@tool
def search_exact(query: str) -> str:
    """
    Caută artefacte în catalogul MINAC după un cuvânt (denumire, subtip, cultură, proveniență).
    Întoarce cel mult 5 rezultate, fiecare cu ID-ul lui.

    Args:
        query: un singur cuvânt de căutat, de ex. 'amforă', 'medical', 'Histria', 'romană'
    """
    # Varianta fragilă: caută textul întreg; „instrumente medicale” nu găsește „instrument medical”.
    q = query.lower().strip()
    gasite = [a for a in ARTEFACTE if q in _text(a)]
    if not gasite:
        return f"Nu am găsit artefacte pentru '{query}'."
    return "\n".join(f"[{a['id']}] {a['denumire']} ({a['cultura']}, {a['provenienta']})"
                     for a in gasite[:5])


@tool
def search_artifacts(query: str) -> str:
    """
    Caută artefacte în catalogul MINAC după cuvinte (denumire, subtip, cultură, proveniență).
    Întoarce cel mult 5 rezultate, cele care potrivesc cele mai multe cuvinte, fiecare cu ID-ul lui.

    Args:
        query: cuvinte de căutat, de ex. 'instrumente medicale romane', 'amforă Histria'
    """
    # Varianta robustă: fiecare cuvânt de cel puțin 4 litere, comparat după primele 5 litere
    # (prinde pluralul și articolul: „medicale” → „medic”, „romane” → „roman”).
    radacini = [w[:5] for w in query.lower().split() if len(w) >= 4]
    scor = [(sum(r in _text(a) for r in radacini), a) for a in ARTEFACTE]
    gasite = [a for s, a in sorted(scor, key=lambda x: -x[0]) if s > 0]
    if not gasite:
        return f"Nu am găsit artefacte pentru '{query}'."
    return "\n".join(f"[{a['id']}] {a['denumire']} ({a['cultura']}, {a['provenienta']})"
                     for a in gasite[:5])


@tool
def get_artifact_details(artifact_id: str) -> str:
    """
    Întoarce fișa completă a unui artefact după ID-ul exact, de forma 'ARH-013'.

    Args:
        artifact_id: ID-ul artefactului, de ex. 'ARH-013'
    """
    a = next((x for x in ARTEFACTE if x["id"] == artifact_id.strip().upper()), None)
    if a is None:
        return f"Nu există artefactul '{artifact_id}'."
    return (f"[{a['id']}] {a['denumire']}. Perioada: {a['perioada']}. "
            f"Proveniență: {a['provenienta']}. Sala: {a['sala']}. {a['descriere'][:300]}")


@tool
def count_by_type(artifact_type: str) -> int:
    """
    Numără artefactele dintr-o categorie de material a catalogului.

    Args:
        artifact_type: exact una dintre: bijuterie, bronz, ceramica, inscriptie, moneda, piatra, sticla
    """
    return sum(1 for a in ARTEFACTE if a["tip"] == artifact_type.strip().lower())


INSTRUCTIUNI = ("Ești ghidul virtual al MINAC (Muzeul de Istorie Națională și Arheologie Constanța). "
                "Răspunzi în română, doar din ce întorc tool-urile. Citezi ID-ul artefactului.")


# ─── experimentul 1: schema generată de @tool ─────────────────────────────────

def exp_schema():
    from smolagents.models import get_tool_json_schema
    print("=== Ce a extras @tool din funcția search_artifacts ===")
    print("name        :", search_artifacts.name)
    print("description :", search_artifacts.description)
    print("inputs      :", json.dumps(search_artifacts.inputs, ensure_ascii=False))
    print("output_type :", search_artifacts.output_type)
    print("\n=== Schema JSON trimisă la API (ToolCallingAgent) ===")
    print(json.dumps(get_tool_json_schema(count_by_type), ensure_ascii=False, indent=1))

    print("\n=== Docstring fără secțiunea Args ===")
    try:
        @tool
        def fara_args(artifact_id: str) -> str:
            """Întoarce fișa unui artefact."""
            return artifact_id
    except Exception as e:
        print(f"{type(e).__name__}: {str(e)[:160]}")

    print("\n=== Fără type hint la parametru ===")
    try:
        @tool
        def fara_tip(artifact_id) -> str:
            """
            Întoarce fișa unui artefact.

            Args:
                artifact_id: ID-ul artefactului
            """
            return artifact_id
    except Exception as e:
        print(f"{type(e).__name__}: {str(e)[:160]}")


# ─── rezumatul unei rulări: pașii din agent.memory ───────────────────────────

def rezumat(agent, t0):
    pasi = [s for s in agent.memory.steps if isinstance(s, ActionStep)]
    tok_in = tok_out = 0
    print(f"\n--- {type(agent).__name__}: {len(pasi)} pași, {time.time() - t0:.0f} s ---")
    for s in pasi:
        if s.token_usage:
            tok_in += s.token_usage.input_tokens
            tok_out += s.token_usage.output_tokens
        apeluri = ", ".join(f"{tc.name}({json.dumps(tc.arguments, ensure_ascii=False)})"
                            for tc in (s.tool_calls or []))
        print(f"pas {s.step_number}: {apeluri or '(fără apel)'}")
        if s.code_action:
            print("   cod:", s.code_action.replace("\n", "\n        "))
        if s.observations:
            print("   obs:", s.observations.strip().replace("\n", " | ")[:220])
        if s.error:
            print(f"   EROARE: {type(s.error).__name__}: {str(s.error)[:160]}")
    print(f"tokeni: {tok_in} intrare, {tok_out} ieșire")


# ─── experimentul 2: ToolCallingAgent ────────────────────────────────────────

def exp_toolcalling():
    agent = ToolCallingAgent(
        tools=[search_artifacts, get_artifact_details, count_by_type],
        model=model(), instructions=INSTRUCTIUNI,
        max_steps=6, verbosity_level=LogLevel.INFO)
    t0 = time.time()
    r = agent.run("Ce instrumente medicale romane are muzeul? Dă detalii despre unul dintre ele.")
    rezumat(agent, t0)
    print("RĂSPUNS:", r)


# ─── experimentul 3: CodeAgent ───────────────────────────────────────────────

def exp_code():
    intrebare = ("Câte artefacte din bronz și câte din ceramica are muzeul? "
                 "Care categorie are mai multe și cu cât?")
    for cls in (CodeAgent, ToolCallingAgent):
        agent = cls(tools=[count_by_type], model=model(), instructions=INSTRUCTIUNI,
                    max_steps=6, verbosity_level=LogLevel.OFF)
        t0 = time.time()
        r = agent.run(intrebare)
        rezumat(agent, t0)
        print("RĂSPUNS:", r)
    print("\nControl (Python):", {t: sum(1 for a in ARTEFACTE if a["tip"] == t) for t in TIPURI})


# ─── experimentul 4: max_steps atins ─────────────────────────────────────────

def exp_limite():
    # Aceeași întrebare ca la toolcalling, dar cu tool-ul fragil search_exact.
    agent = ToolCallingAgent(
        tools=[search_exact, get_artifact_details, count_by_type],
        model=model(), instructions=INSTRUCTIUNI,
        max_steps=4, verbosity_level=LogLevel.OFF)
    t0 = time.time()
    rez = agent.run("Ce instrumente medicale romane are muzeul? Dă detalii despre unul dintre ele.",
                    return_full_result=True)
    rezumat(agent, t0)
    print("state :", rez.state)
    print("output:", str(rez.output)[:400])


EXPERIMENTE = {"schema": exp_schema, "toolcalling": exp_toolcalling,
               "code": exp_code, "limite": exp_limite}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "schema"
    if cmd == "toate":
        for f in EXPERIMENTE.values():
            f()
    elif cmd in EXPERIMENTE:
        EXPERIMENTE[cmd]()
    else:
        print("Comenzi:", ", ".join(EXPERIMENTE), "toate")
