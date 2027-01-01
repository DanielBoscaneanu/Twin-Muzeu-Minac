# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "langgraph==1.2.24",
#     "langchain-core==1.8.5",
#     "langchain-ollama==1.2.0",
#     "langchain-groq==1.2.1",
#     "grandalf==0.8",
# ]
# ///
# Versiuni fixate (decembrie 2026): cu ele s-au obținut ieșirile din prezentarea C07.
# demo_curs/c07_langgraph_minac.py
# Experimentele din prezentarea Curs 07 — LangGraph: agentul ca mașină de stări, pe catalogul MINAC.
#
# Rulare (din folderul twin_muzeu/):
#   uv run demo_curs/c07_langgraph_minac.py graf        # graful ReAct: ASCII + Mermaid (fără LLM)
#   uv run demo_curs/c07_langgraph_minac.py stare       # reducer-i, return parțial, checkpoint (fără LLM)
#   uv run demo_curs/c07_langgraph_minac.py react       # agentul ReAct: noduri, apeluri, tokeni
#   uv run demo_curs/c07_langgraph_minac.py numarare    # întrebarea de numărare din C06
#   uv run demo_curs/c07_langgraph_minac.py limita      # condiția de ieșire cu llama3.2:3b (trei variante)
#   uv run demo_curs/c07_langgraph_minac.py bucla       # condiția de ieșire cu un model simulat care nu se oprește (fără LLM)
#   uv run demo_curs/c07_langgraph_minac.py memorie     # MemorySaver: același thread_id vs. alt thread_id
#   uv run demo_curs/c07_langgraph_minac.py flux        # flux explicit: caută → răspunde → verifică
#   uv run demo_curs/c07_langgraph_minac.py toate
#
# Experimentele cu LLM folosesc llama3.2:3b local (Ollama pornit, `ollama pull llama3.2:3b`).
# Cu Groq: setați DEMO_MODEL=groq și GROQ_API_KEY (modelul openai/gpt-oss-120b).
# Curs 07 — MVMOD.2.1.02 | Universitatea Ovidius Constanța

import json
import operator
import os
import re
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, TypedDict

sys.stdout.reconfigure(encoding="utf-8")   # diacriticele în terminalul Windows

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

ROOT = Path(__file__).resolve().parent.parent
ARTEFACTE = json.loads((ROOT / "date" / "artefacte.json").read_text(encoding="utf-8"))
TIPURI = sorted({a["tip"] for a in ARTEFACTE})
ID_URI = {a["id"] for a in ARTEFACTE}

MODEL = os.environ.get("DEMO_MODEL", "ollama")


def llm():
    """Același graf, alt furnizor: se schimbă doar obiectul chat model."""
    if MODEL == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model="openai/gpt-oss-120b", temperature=0.1)
    from langchain_ollama import ChatOllama
    return ChatOllama(model="llama3.2:3b", temperature=0.1, num_ctx=8192)


# ─── tools MINAC (aceleași ca în C06, cu decoratorul din langchain_core) ──────

def _text(a: dict) -> str:
    return " ".join([a["denumire"], a.get("subtip", ""), a["cultura"], a["provenienta"]]).lower()


def _lista(gasite: list[dict]) -> str:
    return "\n".join(f"[{a['id']}] {a['denumire']} ({a['cultura']}, {a['provenienta']})"
                     for a in gasite[:5])


@tool
def search_exact(query: str) -> str:
    """Caută artefacte în catalogul MINAC după un cuvânt (denumire, subtip, cultură, proveniență).
    Întoarce cel mult 5 rezultate, fiecare cu ID-ul lui.

    Args:
        query: un singur cuvânt de căutat, de ex. 'amforă', 'medical', 'Histria', 'romană'
    """
    # Varianta fragilă: caută textul întreg; „instrumente medicale” nu găsește „instrument medical”.
    q = query.lower().strip()
    gasite = [a for a in ARTEFACTE if q in _text(a)]
    return _lista(gasite) if gasite else f"Nu am găsit artefacte pentru '{query}'."


def cauta(query: str) -> list[dict]:
    """Căutarea robustă din C06: rădăcini de 5 litere, ordonate după numărul de potriviri."""
    radacini = [w[:5] for w in query.lower().split() if len(w) >= 4]
    scor = [(sum(r in _text(a) for r in radacini), a) for a in ARTEFACTE]
    return [a for s, a in sorted(scor, key=lambda x: -x[0]) if s > 0]


@tool
def search_artifacts(query: str) -> str:
    """Caută artefacte în catalogul MINAC după cuvinte (denumire, subtip, cultură, proveniență).
    Întoarce cel mult 5 rezultate, cele care potrivesc cele mai multe cuvinte, fiecare cu ID-ul lui.

    Args:
        query: cuvinte de căutat, de ex. 'instrumente medicale romane', 'amforă Histria'
    """
    gasite = cauta(query)
    return _lista(gasite) if gasite else f"Nu am găsit artefacte pentru '{query}'."


@tool
def get_artifact_details(artifact_id: str) -> str:
    """Întoarce fișa completă a unui artefact după ID-ul exact, de forma 'ARH-013'.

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
    """Numără artefactele dintr-o categorie de material a catalogului.

    Args:
        artifact_type: exact una dintre: bijuterie, bronz, ceramica, inscriptie, moneda, piatra, sticla
    """
    return sum(1 for a in ARTEFACTE if a["tip"] == artifact_type.strip().lower())


SYSTEM = SystemMessage(content=(
    "Ești ghidul virtual al MINAC (Muzeul de Istorie Națională și Arheologie Constanța). "
    "Răspunzi în română, doar din ce întorc tool-urile. Citezi ID-ul artefactului."))

INTREBARE_MEDICALA = "Ce instrumente medicale romane are muzeul? Dă detalii despre unul dintre ele."
INTREBARE_NUMARARE = ("Câte artefacte din bronz și câte din ceramica are muzeul? "
                      "Care categorie are mai multe și cu cât?")


# ─── graful ReAct din suportul de curs (§3), pe tool-urile MINAC ──────────────

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    iteration: int


def construieste(tools, should_continue, checkpointer=None, model=None):
    model = (model or llm()).bind_tools(tools)

    def agent_node(state: AgentState) -> dict:
        response = model.invoke([SYSTEM] + state["messages"])
        return {"messages": [response], "iteration": state.get("iteration", 0) + 1}

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools))
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", should_continue, {"use_tools": "tools", "stop": END})
    workflow.add_edge("tools", "agent")
    return workflow.compile(checkpointer=checkpointer)


def continua_suport(state: AgentState) -> str:
    """should_continue din suport (§3): limita e verificată DUPĂ tool_calls."""
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "use_tools"
    if state.get("iteration", 0) >= 10:
        return "stop"
    return "stop"


def continua_limita_intai(state: AgentState, limita: int = 4) -> str:
    """Ordinea din L07: limita e verificată ÎNAINTE de tool_calls."""
    if state.get("iteration", 0) >= limita:
        return "stop"
    last = state["messages"][-1]
    return "use_tools" if getattr(last, "tool_calls", None) else "stop"


# ─── jurnalul unei rulări: actualizările pe noduri (stream_mode="updates") ────

def ruleaza(app, intrare, config=None, titlu=""):
    config = dict(config or {})
    t0 = time.time()
    tok_in = tok_out = pas = 0
    print(f"\n--- {titlu} ---")
    ultimul = None
    try:
        for upd in app.stream(intrare, config=config, stream_mode="updates"):
            for nod, delta in upd.items():
                if not delta:
                    continue
                pas += 1
                for m in delta.get("messages", []):
                    ultimul = m
                    if isinstance(m, AIMessage):
                        u = m.usage_metadata or {}
                        tok_in += u.get("input_tokens", 0)
                        tok_out += u.get("output_tokens", 0)
                        if m.tool_calls:
                            apeluri = ", ".join(f"{tc['name']}({json.dumps(tc['args'], ensure_ascii=False)})"
                                                for tc in m.tool_calls)
                            print(f"[{pas}] {nod}: {apeluri}")
                        else:
                            print(f"[{pas}] {nod}: răspuns ({len(m.content)} caractere)")
                    elif isinstance(m, ToolMessage):
                        print(f"[{pas}] {nod}: obs {m.name} → {str(m.content).replace(chr(10), ' | ')[:160]}")
                rest = {k: v for k, v in delta.items() if k != "messages"}
                if rest:
                    print(f"      {rest}")
    except GraphRecursionError as e:
        print(f"GraphRecursionError: {str(e).splitlines()[0][:160]}")
    print(f"actualizări de noduri: {pas} | tokeni: {tok_in} intrare, {tok_out} ieșire | {time.time() - t0:.0f} s")
    return ultimul


# ─── experimentul 1: graful (fără LLM) ────────────────────────────────────────

def exp_graf():
    print("versiuni:", {p: version(p) for p in ("langgraph", "langchain-core", "langchain-ollama")})

    class Fals:      # un chat model fals: graful se poate desena fără LLM
        def bind_tools(self, tools): return self
        def invoke(self, msgs): return AIMessage(content="")

    app = construieste([search_artifacts, get_artifact_details, count_by_type], continua_suport,
                       model=Fals())
    print("\n=== app.get_graph().draw_ascii() ===")
    print(app.get_graph().draw_ascii())
    print("=== app.get_graph().draw_mermaid() ===")
    print(app.get_graph().draw_mermaid())

    print("=== cheie lipsă din dicționarul muchiei condiționale ===")
    g = StateGraph(AgentState)
    g.add_node("agent", lambda s: {"iteration": 1})
    g.add_node("tools", lambda s: {})
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", lambda s: "continue", {"use_tools": "tools", "stop": END})
    try:
        g.compile().invoke({"messages": [], "iteration": 0})
    except Exception as e:
        print(f"{type(e).__name__}: {str(e)[:200]}")


# ─── experimentul 2: starea — reducer, return parțial, checkpoint (fără LLM) ──

def exp_stare():
    class Tur(TypedDict):
        jurnal: Annotated[list, operator.add]   # cu reducer: se adaugă
        sala: str                                # fără reducer: se înlocuiește
        vizitate: list[str]                      # listă FĂRĂ reducer: se înlocuiește!

    def intrare(s: Tur) -> dict:
        return {"jurnal": ["intrare"], "sala": "Sala Greacă", "vizitate": ["Sala Greacă"]}

    def romana(s: Tur) -> dict:
        return {"jurnal": ["romană"], "sala": "Sala Romană", "vizitate": ["Sala Romană"]}

    def doar_jurnal(s: Tur) -> dict:
        return {"jurnal": ["notă"]}            # return parțial: sala și vizitate rămân

    g = StateGraph(Tur)
    for n, f in (("intrare", intrare), ("romana", romana), ("nota", doar_jurnal)):
        g.add_node(n, f)
    g.add_edge(START, "intrare"); g.add_edge("intrare", "romana")
    g.add_edge("romana", "nota"); g.add_edge("nota", END)

    print("=== o rulare: intrare → romana → nota ===")
    print(g.compile().invoke({"jurnal": [], "sala": "Intrare", "vizitate": []}))

    print("\n=== cu MemorySaver: un graf cu un singur nod (nota), trei invoke pe același thread_id ===")
    g2 = StateGraph(Tur)
    g2.add_node("nota", doar_jurnal)
    g2.add_edge(START, "nota"); g2.add_edge("nota", END)
    app = g2.compile(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "vizitator_01"}}
    app.invoke({"jurnal": ["start"], "sala": "Sala Romană", "vizitate": ["Sala Greacă", "Sala Romană"]}, cfg)
    print("invoke 1                      :", app.get_state(cfg).values)
    # ca în L07 (run_tour): la fiecare apel trimitem din nou valorile inițiale
    app.invoke({"jurnal": ["revin"], "sala": "Intrare", "vizitate": []}, cfg)
    print("invoke 2, cu valorile inițiale:", app.get_state(cfg).values)
    app.invoke({"jurnal": ["revin"]}, cfg)
    print("invoke 3, doar mesajul nou    :", app.get_state(cfg).values)
    print("checkpoint-uri salvate:", len(list(app.get_state_history(cfg))))


# ─── experimentul 3: agentul ReAct ────────────────────────────────────────────

def exp_react():
    app = construieste([search_artifacts, get_artifact_details, count_by_type], continua_suport)
    m = ruleaza(app, {"messages": [HumanMessage(INTREBARE_MEDICALA)], "iteration": 0},
                {"recursion_limit": 13}, "ReAct, întrebarea medicală (ca în C06)")
    print("RĂSPUNS:", m.content if m else None)


def exp_numarare():
    app = construieste([count_by_type], continua_suport)
    m = ruleaza(app, {"messages": [HumanMessage(INTREBARE_NUMARARE)], "iteration": 0},
                {"recursion_limit": 13}, "ReAct, întrebarea de numărare (ca în C06)")
    print("RĂSPUNS:", m.content if m else None)
    print("Control (Python):", {t: sum(1 for a in ARTEFACTE if a["tip"] == t) for t in TIPURI})


# ─── experimentul 4: condiția de ieșire ───────────────────────────────────────

def exp_limita():
    tools = [search_exact, get_artifact_details, count_by_type]
    intrare = {"messages": [HumanMessage(INTREBARE_MEDICALA)], "iteration": 0}

    print("\n##### A. should_continue din suport + recursion_limit=10 #####")
    m = ruleaza(construieste(tools, continua_suport), intrare, {"recursion_limit": 10}, "A")
    print("ultimul mesaj:", type(m).__name__, repr(getattr(m, "content", ""))[:300],
          "| tool_calls:", bool(getattr(m, "tool_calls", None)))

    print("\n##### B. limita verificată întâi (ordinea din L07), limita=4 #####")
    m = ruleaza(construieste(tools, continua_limita_intai), intrare, {}, "B")
    print("ultimul mesaj:", type(m).__name__, repr(getattr(m, "content", ""))[:300],
          "| tool_calls:", bool(getattr(m, "tool_calls", None)))

    print("\n##### C. limita duce la un nod de rezervă (garda în graf) #####")
    model = llm().bind_tools(tools)

    def agent_node(state):
        return {"messages": [model.invoke([SYSTEM] + state["messages"])],
                "iteration": state["iteration"] + 1}

    def rezerva(state):
        return {"messages": [AIMessage("Nu am găsit informația în catalogul MINAC.")]}

    def decide(state):
        last = state["messages"][-1]
        if not last.tool_calls:
            return "stop"
        return "rezerva" if state["iteration"] >= 4 else "use_tools"

    g = StateGraph(AgentState)
    g.add_node("agent", agent_node); g.add_node("tools", ToolNode(tools)); g.add_node("rezerva", rezerva)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", decide, {"use_tools": "tools", "rezerva": "rezerva", "stop": END})
    g.add_edge("tools", "agent"); g.add_edge("rezerva", END)
    m = ruleaza(g.compile(), intrare, {}, "C")
    print("RĂSPUNS:", m.content if m else None)


class Insistent:
    """Model simulat (fără LLM) care cere mereu aceeași căutare: bucla nu se termină singură."""
    def bind_tools(self, tools): return self
    def invoke(self, msgs):
        return AIMessage(content="", tool_calls=[{"name": "search_exact", "id": f"c{len(msgs)}",
                                                  "args": {"query": "instrumente medicale"}}])


def exp_bucla():
    tools = [search_exact]
    intrare = {"messages": [HumanMessage(INTREBARE_MEDICALA)], "iteration": 0}

    print("##### A. should_continue din suport (limita după tool_calls), recursion_limit=10 #####")
    ruleaza(construieste(tools, continua_suport, model=Insistent()), intrare, {"recursion_limit": 10}, "A")

    print("\n##### A'. aceeași funcție, fără recursion_limit (implicit) #####")
    ruleaza(construieste(tools, continua_suport, model=Insistent()), intrare, {}, "A'")

    print("\n##### B. limita verificată întâi (ordinea din L07), limita=4 #####")
    m = ruleaza(construieste(tools, continua_limita_intai, model=Insistent()), intrare, {}, "B")
    print("ultimul mesaj:", type(m).__name__, "| content:", repr(m.content),
          "| tool_calls fără răspuns:", len(m.tool_calls))


# ─── experimentul 5: checkpointing ────────────────────────────────────────────

def exp_memorie():
    app = construieste([search_artifacts, get_artifact_details, count_by_type], continua_suport,
                       checkpointer=MemorySaver())
    t1 = {"configurable": {"thread_id": "vizitator_01"}, "recursion_limit": 13}
    t2 = {"configurable": {"thread_id": "vizitator_02"}, "recursion_limit": 13}
    m = ruleaza(app, {"messages": [HumanMessage("Ce instrumente medicale romane are muzeul?")],
                      "iteration": 0}, t1, "thread vizitator_01, mesajul 1")
    print("RĂSPUNS:", m.content)
    urmare = "Din ce material este primul dintre ele și de unde provine?"
    m = ruleaza(app, {"messages": [HumanMessage(urmare)], "iteration": 0}, t1,
                "thread vizitator_01, mesajul 2")
    print("RĂSPUNS:", m.content)
    print("mesaje în starea thread-ului 1:", len(app.get_state(t1).values["messages"]))
    m = ruleaza(app, {"messages": [HumanMessage(urmare)], "iteration": 0}, t2,
                "thread vizitator_02, aceeași întrebare")
    print("RĂSPUNS:", m.content)
    print("mesaje în starea thread-ului 2:", len(app.get_state(t2).values["messages"]))


# ─── experimentul 6: flux explicit cu verificare ──────────────────────────────

class Flux(TypedDict):
    intrebare: str
    rezultate: list[dict]
    raspuns: str
    citate: list[str]
    incercari: int
    motiv: str


def exp_flux():
    model = llm()

    def cauta_nod(s: Flux) -> dict:            # cod, nu LLM: căutarea e mereu făcută
        return {"rezultate": cauta(s["intrebare"])[:5]}

    def raspunde_nod(s: Flux) -> dict:         # LLM: formulează, din rezultatele date
        fise = "\n".join(f"[{a['id']}] {a['denumire']}. {a['perioada']}. {a['provenienta']}. "
                         f"{a['descriere'][:200]}" for a in s["rezultate"])
        cerinta = (f"Întrebare: {s['intrebare']}\n\nFișe din catalog:\n{fise}\n\n"
                   "Răspunde în română, doar din fișe, și citează ID-urile între paranteze drepte.")
        if s.get("motiv"):
            cerinta += f"\n\nRăspunsul anterior a fost respins: {s['motiv']}"
        r = model.invoke([SYSTEM, HumanMessage(cerinta)])
        return {"raspuns": r.content, "incercari": s["incercari"] + 1}

    def verifica_nod(s: Flux) -> dict:         # cod: ID-urile citate există în fișele date?
        citate = sorted(set(re.findall(r"[A-Z]{3}-\d{3}", s["raspuns"])))
        date = {a["id"] for a in s["rezultate"]}
        if not citate:
            motiv = "nu citează niciun ID"
        elif not set(citate) <= date:
            motiv = f"citează ID-uri care nu sunt în fișe: {sorted(set(citate) - date)}"
        else:
            motiv = ""
        return {"citate": citate, "motiv": motiv}

    def rezerva_nod(s: Flux) -> dict:
        return {"raspuns": "Nu am găsit informația în catalogul MINAC."}

    def dupa_cautare(s: Flux) -> str:
        return "raspunde" if s["rezultate"] else "rezerva"

    def dupa_verificare(s: Flux) -> str:
        if not s["motiv"]:
            return "gata"
        return "reincearca" if s["incercari"] < 2 else "rezerva"

    g = StateGraph(Flux)
    g.add_node("cauta", cauta_nod); g.add_node("raspunde", raspunde_nod)
    g.add_node("verifica", verifica_nod); g.add_node("rezerva", rezerva_nod)
    g.add_edge(START, "cauta")
    g.add_conditional_edges("cauta", dupa_cautare, {"raspunde": "raspunde", "rezerva": "rezerva"})
    g.add_edge("raspunde", "verifica")
    g.add_conditional_edges("verifica", dupa_verificare,
                            {"gata": END, "reincearca": "raspunde", "rezerva": "rezerva"})
    g.add_edge("rezerva", END)
    app = g.compile()
    print("=== graful fluxului (Mermaid) ===")
    print(app.get_graph().draw_mermaid())

    for q in (INTREBARE_MEDICALA, "Ce sarcofage egiptene are muzeul?", "Ce amfore de la Histria are muzeul?"):
        t0 = time.time()
        print(f"\n--- {q} ---")
        traseu = []
        stare = {"intrebare": q, "rezultate": [], "raspuns": "", "citate": [], "incercari": 0, "motiv": ""}
        for upd in app.stream(stare, stream_mode="updates"):
            for nod, delta in upd.items():
                traseu.append(nod)
                stare.update(delta or {})
                if nod == "cauta":
                    print("cauta    →", [a["id"] for a in delta["rezultate"]])
                elif nod == "verifica":
                    print("verifica →", delta["citate"], "|", delta["motiv"] or "OK")
        print("traseu:", " → ".join(traseu), f"| {time.time() - t0:.0f} s")
        print("RĂSPUNS:", stare["raspuns"][:500])


EXPERIMENTE = {"graf": exp_graf, "stare": exp_stare, "react": exp_react, "numarare": exp_numarare,
               "limita": exp_limita, "bucla": exp_bucla, "memorie": exp_memorie, "flux": exp_flux}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "graf"
    if cmd == "toate":
        for f in EXPERIMENTE.values():
            f()
    elif cmd in EXPERIMENTE:
        EXPERIMENTE[cmd]()
    else:
        print("Comenzi:", ", ".join(EXPERIMENTE), "toate")
