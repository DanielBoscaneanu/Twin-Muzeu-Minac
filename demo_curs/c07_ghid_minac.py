# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "langgraph==1.2.24",
#     "langchain-core==1.8.5",
#     "langchain-ollama==1.2.0",
#     "langchain-groq==1.2.1",
#     "langgraph-checkpoint-sqlite==3.1.3",
#     "fastapi==0.128.0",
#     "uvicorn==0.40.0",
# ]
# ///
# demo_curs/c07_ghid_minac.py — scriptul care însoțește prezentarea Curs 07 (LangGraph).
# Un singur fișier, toate conceptele, pe un singur exemplu: ghidul virtual MINAC.
#
#   Concept                                   Unde, în acest fișier
#   ───────────────────────────────────────── ─────────────────────────────────────────────
#   Starea: MessagesState + reducer           GhidState
#   Tool-uri: @tool, schema din docstring     search_artifacts, get_artifact_details, count_by_type
#   Tool care întoarce Command                rezerva_tur
#   Tool cu store injectat (InjectedStore)    retine_preferinta
#   Nod cu config și store                    agent() din construieste_ghid
#   Router cu Literal; aprobare cu interrupt  ruteaza(), aprobare()
#   Command(goto=..., update=...)             aprobare()
#   RetryPolicy                               construieste_ghid
#   Send (map-reduce), subgraf                construieste_plan, cmd_plan
#   Checkpointer: InMemorySaver, SqliteSaver  cmd_demo, cmd_chat
#   Istoric, update_state, ramificare         cmd_istoric
#   Store: memorie între thread-uri           cmd_memorie
#   Streaming: updates, messages, custom      cmd_stream
#   API REST cu FastAPI: /chat, /resume       cmd_serve
#
# Rulare (din folderul twin_muzeu/):
#   uv run demo_curs/c07_ghid_minac.py graf                  # cele două grafuri, în Mermaid (fără LLM)
#   uv run demo_curs/c07_ghid_minac.py demo [--offline]      # conversație: tool-uri, o rezervare aprobată, una refuzată
#   uv run demo_curs/c07_ghid_minac.py istoric [--offline]   # get_state_history, update_state, reluare dintr-un checkpoint
#   uv run demo_curs/c07_ghid_minac.py memorie [--offline]   # store: preferința trece de la un thread la altul
#   uv run demo_curs/c07_ghid_minac.py plan [săli...]        # Send: câte o ramură pe sală, apoi combinare; graful ca subgraf
#   uv run demo_curs/c07_ghid_minac.py stream [--offline]    # stream_mode: updates, messages, custom
#   uv run demo_curs/c07_ghid_minac.py chat --thread t1      # conversație interactivă, memorie în SQLite, aprobări
#   uv run demo_curs/c07_ghid_minac.py serve                 # API REST pe portul 8000 (deschideți /docs)
#
# Modelul: implicit llama3.2:3b local (Ollama pornit). --offline: un model scriptat, fără rețea și fără LLM,
# care face aceleași cereri de tool-uri la fiecare rulare (pentru demonstrații sigure). Cu Groq: DEMO_MODEL=groq
# și GROQ_API_KEY setată. Graful este același în toate cazurile; se schimbă doar obiectul chat model.
# Curs 07 — MVMOD.2.1.02 | Universitatea Ovidius Constanța

import json
import operator
import os
import re
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Annotated, Literal, TypedDict

sys.stdout.reconfigure(encoding="utf-8")   # diacriticele în terminalul Windows
sys.stdin.reconfigure(encoding="utf-8")

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import InjectedStore, ToolNode
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, RetryPolicy, Send, interrupt

ROOT = Path(__file__).resolve().parent.parent
ARTEFACTE = json.loads((ROOT / "date" / "artefacte.json").read_text(encoding="utf-8"))
TIPURI = sorted({a["tip"] for a in ARTEFACTE})
SALI = sorted({a["sala"] for a in ARTEFACTE})
OFFLINE = "--offline" in sys.argv or os.environ.get("DEMO_MODEL") == "offline"


# ═══ 1. Starea ═══════════════════════════════════════════════════════════════
# MessagesState are deja cheia messages, cu reducer-ul add_messages (adaugă mesajele noi și
# înlocuiește un mesaj cu același id). Adăugăm o cheie: rezervările, cu reducer operator.add.

class GhidState(MessagesState):
    rezervari: Annotated[list[str], operator.add]


# ═══ 2. Tool-urile ═══════════════════════════════════════════════════════════

def _text(a: dict) -> str:
    return " ".join([a["denumire"], a.get("subtip", ""), a["cultura"], a["provenienta"]]).lower()


def cauta(query: str) -> list[dict]:
    """Căutarea din C06–C07: rădăcini de 5 litere, ordonate după numărul de potriviri."""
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
    gasite = cauta(query)[:5]
    try:                                   # în graf: un eveniment pentru stream_mode="custom"
        get_stream_writer()({"cautare": query, "gasite": len(gasite)})
    except RuntimeError:                   # apelat direct, în afara unui graf
        pass
    if not gasite:
        return f"Nu am găsit artefacte pentru '{query}'."
    return "\n".join(f"[{a['id']}] {a['denumire']} ({a['cultura']}, {a['provenienta']})" for a in gasite)


@tool
def get_artifact_details(artifact_id: str) -> str:
    """Întoarce fișa completă a unui artefact după ID-ul exact (trei litere, cratimă, trei cifre).

    Args:
        artifact_id: ID-ul artefactului, așa cum apare în rezultatele căutării
    """
    a = next((x for x in ARTEFACTE if x["id"] == artifact_id.strip().upper()), None)
    if a is None:
        return f"Nu există artefactul '{artifact_id}'."
    return (f"[{a['id']}] {a['denumire']}. Perioada: {a['perioada']}. Material: {a['material']}. "
            f"Proveniență: {a['provenienta']}. Sala: {a['sala']}. {a['descriere'][:300]}")


@tool
def count_by_type(artifact_type: str) -> int:
    """Numără artefactele dintr-o categorie de material a catalogului.

    Args:
        artifact_type: exact una dintre: bijuterie, bronz, ceramica, inscriptie, moneda, piatra, sticla
    """
    return sum(1 for a in ARTEFACTE if a["tip"] == artifact_type.strip().lower())


def _sala(nume: str) -> str | None:
    n = nume.lower().replace("sala", "").strip()
    potrivite = [s for s in SALI if n and n[:5] in s.lower()]
    return min(potrivite, key=len) if potrivite else None     # „Romană” → Sala Romană, nu Sala Romano-Bizantină


@tool
def rezerva_tur(sala: str, data: str, persoane: int,
                tool_call_id: Annotated[str, InjectedToolCallId]) -> Command | str:
    """Rezervă un tur ghidat într-o sală a muzeului. Rezervarea trebuie aprobată de personalul muzeului.

    Args:
        sala: numele sălii, de ex. 'Sala Romană'
        data: ziua turului, de ex. 'sâmbătă'
        persoane: numărul de vizitatori, între 1 și 30
    """
    s = _sala(sala)
    if s is None:
        return f"Sala '{sala}' nu există. Săli: {', '.join(SALI)}."
    if not 1 <= persoane <= 30:
        return "Un tur ghidat are între 1 și 30 de persoane."
    rez = f"{s}, {data}, {persoane} pers."
    # Command dintr-un tool: actualizează orice cheie a stării, nu doar messages.
    # ToolMessage trebuie să poarte tool_call_id, altfel cererea de tool rămâne fără răspuns.
    return Command(update={"rezervari": [rez],
                           "messages": [ToolMessage(f"Rezervare confirmată: {rez}", tool_call_id=tool_call_id)]})


@tool
def retine_preferinta(cheie: str, valoare: str, config: RunnableConfig,
                      store: Annotated[BaseStore, InjectedStore()]) -> str:
    """Reține o preferință a vizitatorului pentru vizitele următoare (de ex. limba explicațiilor).

    Args:
        cheie: numele preferinței, de ex. 'limba'
        valoare: valoarea preferinței, de ex. 'engleză'
    """
    vizitator = config["configurable"].get("vizitator", "anonim")
    store.put(("vizitatori", vizitator), cheie, {"valoare": valoare})
    return f"Am reținut: {cheie} = {valoare}."


TOOLS = [search_artifacts, get_artifact_details, count_by_type, rezerva_tur, retine_preferinta]


# ═══ 3. Modelul ══════════════════════════════════════════════════════════════

class Scriptat(BaseChatModel):
    """Model offline: cereri de tool-uri după cuvinte cheie, răspunsuri din rezultatele tool-urilor.
    Nu „înțelege” nimic; există ca graful să poată fi demonstrat fără rețea și cu aceeași ieșire."""

    @property
    def _llm_type(self) -> str:
        return "scriptat"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._raspuns(messages))])

    @staticmethod
    def _apel(name: str, **args) -> dict:
        return {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}

    def _raspuns(self, messages) -> AIMessage:
        ultim = messages[-1]
        if isinstance(ultim, ToolMessage):                      # după tool-uri: răspunsul final
            obs = []
            for m in reversed(messages):
                if not isinstance(m, ToolMessage):
                    break
                obs.insert(0, str(m.content).replace("\n", "; "))
            if any(o.startswith("Refuzat") for o in obs):
                return AIMessage("Rezervarea nu a fost făcută: personalul muzeului a refuzat-o.")
            return AIMessage("Din catalogul MINAC: " + " | ".join(o[:220] for o in obs))
        text = str(ultim.content)
        t = text.lower()
        if "fișele din sală" in t:                              # nodul planifica_sala
            denumiri = re.findall(r"\] ([^.]+)\.", text)
            return AIMessage(f"Începeți cu {denumiri[0]}" + (f", apoi {denumiri[1]}." if len(denumiri) > 1 else "."))
        if "rezerv" in t:
            zi = next((z for z in ("luni", "marți", "miercuri", "joi", "vineri", "sâmbătă", "duminică") if z in t), "azi")
            nr = re.search(r"\d+", t)
            sala = re.search(r"sala (\w+)", t)
            return AIMessage("", tool_calls=[self._apel("rezerva_tur", sala=f"Sala {sala.group(1)}" if sala else "",
                                                         data=zi, persoane=int(nr.group()) if nr else 1)])
        if "prefer" in t:
            limba = next((l for l in ("engleză", "franceză", "germană", "română") if l in t), "română")
            return AIMessage("", tool_calls=[self._apel("retine_preferinta", cheie="limba", valoare=limba)])
        if "câte" in t:
            tipuri = [tp for tp in TIPURI if tp[:5] in t]
            return AIMessage("", tool_calls=[self._apel("count_by_type", artifact_type=tp) for tp in tipuri])
        idul = re.search(r"[A-Z]{3}-\d{3}", text)
        if idul:
            return AIMessage("", tool_calls=[self._apel("get_artifact_details", artifact_id=idul.group())])
        return AIMessage("", tool_calls=[self._apel("search_artifacts", query=text)])


def model_chat() -> BaseChatModel:
    """Același graf, alt furnizor: se schimbă doar obiectul chat model."""
    if OFFLINE:
        return Scriptat()
    if os.environ.get("DEMO_MODEL") == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model="openai/gpt-oss-120b", temperature=0.1)
    from langchain_ollama import ChatOllama
    return ChatOllama(model="llama3.2:3b", temperature=0.1, num_ctx=8192)


# ═══ 4. Graful ghidului: ReAct cu o poartă de aprobare ═══════════════════════

SYSTEM = ("Ești ghidul virtual al MINAC (Muzeul de Istorie Națională și Arheologie Constanța). "
          "Răspunzi în română, doar din ce întorc tool-urile, și citezi ID-ul artefactului. "
          "Pentru rezervări folosești rezerva_tur.")


def ruteaza(state: GhidState) -> Literal["tools", "aprobare", "__end__"]:
    """Router: fără cereri de tool → END; o rezervare → aprobare; altfel → tools."""
    apeluri = state["messages"][-1].tool_calls
    if not apeluri:
        return END
    if any(c["name"] == "rezerva_tur" for c in apeluri):
        return "aprobare"
    return "tools"


def aprobare(state: GhidState) -> Command[Literal["tools", "agent"]]:
    """Oprește graful până răspunde un om. La reluare, nodul rulează din nou de la prima linie."""
    apeluri = state["messages"][-1].tool_calls
    decizie = interrupt({"intrebare": "Aprobați rezervarea?",
                         "rezervari": [c["args"] for c in apeluri if c["name"] == "rezerva_tur"]})
    if decizie:
        return Command(goto="tools")
    # Fiecare cerere de tool primește un ToolMessage, și cea refuzată.
    refuzuri = [ToolMessage("Refuzat de personalul muzeului.", tool_call_id=c["id"]) for c in apeluri]
    return Command(goto="agent", update={"messages": refuzuri})


def construieste_ghid(model: BaseChatModel, checkpointer=None, store=None):
    model_cu_tools = model.bind_tools(TOOLS)

    def agent(state: GhidState, config: RunnableConfig, *, store: BaseStore):
        vizitator = config["configurable"].get("vizitator", "anonim")
        sistem = SYSTEM
        if store is not None:
            pref = store.search(("vizitatori", vizitator))
            if pref:
                sistem += " Preferințele vizitatorului: " + "; ".join(
                    f"{p.key} = {p.value['valoare']}" for p in pref) + "."
        raspuns = model_cu_tools.invoke([SystemMessage(sistem)] + state["messages"])
        return {"messages": [raspuns]}                       # actualizare parțială

    builder = StateGraph(GhidState)
    builder.add_node("agent", agent, retry_policy=RetryPolicy(max_attempts=2))
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_node("aprobare", aprobare)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", ruteaza, ["tools", "aprobare", END])
    builder.add_edge("tools", "agent")                       # bucla ReAct
    return builder.compile(checkpointer=checkpointer, store=store)


# ═══ 5. Graful planului de vizită: Send (map-reduce) ═════════════════════════

class PlanState(TypedDict):
    sali: list[str]
    planuri: Annotated[list[str], operator.add]              # ramurile paralele își adună rezultatele aici
    rezumat: str


class SalaInput(TypedDict):
    sala: str


def construieste_plan(model: BaseChatModel):
    def imparte(state: PlanState) -> list[Send]:
        return [Send("planifica_sala", {"sala": s}) for s in state["sali"]]

    def planifica_sala(inp: SalaInput) -> dict:              # primește doar intrarea ei, nu toată starea
        fise = "\n".join(f"[{a['id']}] {a['denumire']}. {a['perioada']}."
                         for a in ARTEFACTE if a["sala"] == inp["sala"])
        cerere = (f"Fișele din sală ({inp['sala']}):\n{fise}\n\n"
                  "Propune în două propoziții, în română, ordinea în care vizitatorul vede piesele.")
        t0 = time.time()
        text = model.invoke([HumanMessage(cerere)]).content
        return {"planuri": [f"{inp['sala']} ({time.time() - t0:.0f} s): {text.strip()}"]}

    def combina(state: PlanState) -> dict:
        return {"rezumat": "\n".join(state["planuri"])}

    builder = StateGraph(PlanState)
    builder.add_node("planifica_sala", planifica_sala)
    builder.add_node("combina", combina)
    builder.add_conditional_edges(START, imparte, ["planifica_sala"])
    builder.add_edge("planifica_sala", "combina")            # combina rulează o dată, după toate ramurile
    builder.add_edge("combina", END)
    return builder.compile()


# ═══ 6. Comenzile ════════════════════════════════════════════════════════════

def afiseaza(chunk: dict) -> None:
    """O actualizare din stream_mode="updates": {nod: ce a întors}."""
    for nod, delta in chunk.items():
        if nod == "__interrupt__":
            print(f"  [interrupt] {delta[0].value}")
            continue
        for m in (delta or {}).get("messages", []):
            if isinstance(m, AIMessage) and m.tool_calls:
                print(f"  [{nod}] cere: " + ", ".join(
                    f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)})" for c in m.tool_calls))
            elif isinstance(m, AIMessage):
                print(f"  [{nod}] răspuns: {m.content[:300]}")
            elif isinstance(m, ToolMessage):
                print(f"  [{nod}] {m.name or 'refuz'} → {str(m.content).replace(chr(10), ' | ')[:160]}")
        if (delta or {}).get("rezervari"):
            print(f"  [{nod}] rezervari += {delta['rezervari']}")


def mesaj(graph, text: str, cfg: dict, aproba=None) -> None:
    """Trimite un mesaj; dacă graful se oprește la aprobare, răspunde cu aproba (sau întreabă)."""
    print(f"\nVIZITATOR: {text}")
    t0 = time.time()
    intrare = {"messages": [HumanMessage(text)]}
    while True:
        for chunk in graph.stream(intrare, cfg, stream_mode="updates"):
            afiseaza(chunk)
        snap = graph.get_state(cfg)
        if not snap.interrupts:
            break
        if aproba is None:
            raspuns = input(f"  {snap.interrupts[0].value['intrebare']} (d/n) ").strip().lower() == "d"
        else:
            raspuns = aproba
            print(f"  [personal] {'aprobă' if raspuns else 'refuză'}")
        intrare = Command(resume=raspuns)                    # același thread: reluare
    print(f"  ({time.time() - t0:.0f} s)")


CFG = {"recursion_limit": 25}


def cmd_graf():
    g = construieste_ghid(Scriptat())
    print("=== graful ghidului ===")
    print(g.get_graph().draw_mermaid())
    print("=== graful planului (Send) ===")
    print(construieste_plan(Scriptat()).get_graph().draw_mermaid())


def cmd_demo():
    graph = construieste_ghid(model_chat(), InMemorySaver(), InMemoryStore())
    cfg = {"configurable": {"thread_id": "vizitator_01", "vizitator": "ana"}, **CFG}
    mesaj(graph, "Câte artefacte din bronz și câte din ceramica are muzeul?", cfg)
    mesaj(graph, "Ce instrumente medicale romane are muzeul?", cfg)
    mesaj(graph, "Vreau să rezerv un tur ghidat în Sala Romană sâmbătă, pentru 12 persoane.", cfg, aproba=True)
    mesaj(graph, "Rezervă și un tur în Sala Greacă luni, pentru 8 persoane.", cfg, aproba=False)
    st = graph.get_state(cfg).values
    print(f"\nStarea finală: {len(st['messages'])} mesaje | rezervari = {st['rezervari']}")
    print(f"Checkpoint-uri pe thread: {len(list(graph.get_state_history(cfg)))}")


def cmd_istoric():
    graph = construieste_ghid(model_chat(), InMemorySaver(), InMemoryStore())
    cfg = {"configurable": {"thread_id": "vizitator_02"}, **CFG}
    mesaj(graph, "Vreau să rezerv un tur ghidat în Sala Romană sâmbătă, pentru 12 persoane.", cfg, aproba=True)
    istoric = list(graph.get_state_history(cfg))             # de la cel mai nou la cel mai vechi
    print("\n=== get_state_history (cel mai nou primul) ===")
    for s in istoric:
        print(f"  pas {s.metadata.get('step'):>2} | next={s.next} | mesaje={len(s.values.get('messages', []))} "
              f"| rezervari={s.values.get('rezervari')}")
    print("\n=== update_state(cfg, {'rezervari': []}) ===")
    graph.update_state(cfg, {"rezervari": []})
    print("  rezervari după:", graph.get_state(cfg).values["rezervari"], "← reducer-ul operator.add a adăugat [], nu a golit")
    print("\n=== reluare din checkpoint-ul dinaintea primei aprobări, cu altă decizie ===")
    inainte = [s for s in istoric if s.next == ("aprobare",)][-1]           # cel mai vechi
    for chunk in graph.stream(None, inainte.config, stream_mode="updates"):   # reia de la acel pas
        afiseaza(chunk)
    while graph.get_state(cfg).interrupts:                  # pe ramura nouă, personalul refuză
        for chunk in graph.stream(Command(resume=False), cfg, stream_mode="updates"):
            afiseaza(chunk)
    print("  rezervari pe ramura nouă:", graph.get_state(cfg).values["rezervari"])
    print("  checkpoint-uri acum:", len(list(graph.get_state_history(cfg))))


def cmd_memorie():
    store = InMemoryStore()
    graph = construieste_ghid(model_chat(), InMemorySaver(), store)
    t1 = {"configurable": {"thread_id": "luni", "vizitator": "ana"}, **CFG}
    t2 = {"configurable": {"thread_id": "marti", "vizitator": "ana"}, **CFG}
    # aproba=False: dacă modelul cere totuși o rezervare (llama3.2:3b a făcut-o), personalul o refuză
    mesaj(graph, "Prefer ca explicațiile să fie în engleză. Te rog să reții asta.", t1, aproba=False)
    print("\nstore.search(('vizitatori', 'ana')):",
          [(p.key, p.value) for p in store.search(("vizitatori", "ana"))])
    mesaj(graph, "Ce amfore are muzeul?", t2, aproba=False)
    print("\nmesaje pe thread-ul 'marti':", len(graph.get_state(t2).values["messages"]),
          "(istoricul de luni nu e aici; preferința vine din store)")


def cmd_plan():
    sali = [a for a in sys.argv[2:] if not a.startswith("--")] or ["Sala Romană", "Sala Greacă", "Sala Numismatică"]
    sali = [_sala(s) or s for s in sali]
    plan = construieste_plan(model_chat())
    print(f"=== Send: câte o ramură pe sală ({len(sali)}) ===")
    t0 = time.time()
    for chunk in plan.stream({"sali": sali, "planuri": []}, stream_mode="updates"):
        for nod, delta in chunk.items():
            print(f"  [{nod}] {json.dumps(delta, ensure_ascii=False)[:200]}")
    print(f"  total: {time.time() - t0:.0f} s")

    print("\n=== același graf, ca subgraf într-un graf părinte (chei diferite: nod-adaptor) ===")

    class VizitaState(MessagesState):
        sali_alese: list[str]

    def plan_pentru_vizitator(state: VizitaState) -> dict:
        out = plan.invoke({"sali": state["sali_alese"], "planuri": []})
        return {"messages": [AIMessage(out["rezumat"])]}

    parinte = StateGraph(VizitaState)
    parinte.add_node("plan_pentru_vizitator", plan_pentru_vizitator)
    parinte.add_edge(START, "plan_pentru_vizitator")
    parinte.add_edge("plan_pentru_vizitator", END)
    rez = parinte.compile().invoke({"messages": [], "sali_alese": sali[:2]})
    print(rez["messages"][-1].content)


def cmd_stream():
    graph = construieste_ghid(model_chat(), InMemorySaver(), InMemoryStore())
    cfg = {"configurable": {"thread_id": "s1"}, **CFG}
    intrare = {"messages": [HumanMessage("Ce amfore de la Histria are muzeul?")]}
    print("=== stream_mode=['updates', 'messages', 'custom'] ===")
    for mod, chunk in graph.stream(intrare, cfg, stream_mode=["updates", "messages", "custom"]):
        if mod == "messages":
            token, meta = chunk
            if meta["langgraph_node"] != "agent":           # și ToolMessage-urile trec prin acest mod
                print(f"\n  [messages, nodul {meta['langgraph_node']}] {str(token.content)[:80]} ...")
            elif token.content:
                print(token.content, end="", flush=True)    # tokenii modelului, pe măsură ce sosesc
        elif mod == "custom":
            print(f"\n  [custom] {chunk}")
        else:
            print(f"\n  [updates] noduri: {list(chunk)}")
    print()


def cmd_chat():
    from langgraph.checkpoint.sqlite import SqliteSaver
    thread = sys.argv[sys.argv.index("--thread") + 1] if "--thread" in sys.argv else "t1"
    conn = sqlite3.connect(ROOT / "demo_curs" / "c07_ghid.sqlite", check_same_thread=False)
    graph = construieste_ghid(model_chat(), SqliteSaver(conn), InMemoryStore())
    cfg = {"configurable": {"thread_id": thread, "vizitator": thread}, **CFG}
    n = len(graph.get_state(cfg).values.get("messages", []))
    print(f"Thread '{thread}' ({n} mesaje salvate). Comenzi: /stare, /istoric, /iesire")
    while True:
        text = input("\nVIZITATOR> ").strip()
        if text in ("/iesire", ""):
            break
        if text == "/stare":
            v = graph.get_state(cfg).values
            print(f"  {len(v.get('messages', []))} mesaje | rezervari = {v.get('rezervari', [])}")
        elif text == "/istoric":
            for s in graph.get_state_history(cfg):
                print(f"  pas {s.metadata.get('step'):>2} | next={s.next}")
        else:
            mesaj(graph, text, cfg)


def cmd_serve():
    from fastapi import FastAPI
    from langgraph.checkpoint.sqlite import SqliteSaver
    from pydantic import BaseModel
    import uvicorn

    conn = sqlite3.connect(ROOT / "demo_curs" / "c07_ghid.sqlite", check_same_thread=False)
    graph = construieste_ghid(model_chat(), SqliteSaver(conn), InMemoryStore())
    app = FastAPI(title="Ghidul MINAC (LangGraph)")

    class ChatIn(BaseModel):
        thread_id: str
        message: str

    class ResumeIn(BaseModel):
        thread_id: str
        approve: bool

    def raspuns(cfg: dict) -> dict:
        snap = graph.get_state(cfg)
        if snap.interrupts:
            return {"status": "asteapta_aprobare", "interrupt": snap.interrupts[0].value}
        return {"status": "gata", "raspuns": snap.values["messages"][-1].content,
                "rezervari": snap.values.get("rezervari", [])}

    @app.post("/chat")
    def chat(body: ChatIn):
        cfg = {"configurable": {"thread_id": body.thread_id}, **CFG}
        graph.invoke({"messages": [HumanMessage(body.message)]}, cfg)
        return raspuns(cfg)

    @app.post("/resume")
    def resume(body: ResumeIn):
        cfg = {"configurable": {"thread_id": body.thread_id}, **CFG}
        graph.invoke(Command(resume=body.approve), cfg)
        return raspuns(cfg)

    uvicorn.run(app, host="127.0.0.1", port=8000)


COMENZI = {"graf": cmd_graf, "demo": cmd_demo, "istoric": cmd_istoric, "memorie": cmd_memorie,
           "plan": cmd_plan, "stream": cmd_stream, "chat": cmd_chat, "serve": cmd_serve}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "graf"
    if cmd not in COMENZI:
        sys.exit("Comenzi: " + ", ".join(COMENZI))
    print(f"[model: {'scriptat (offline)' if OFFLINE else os.environ.get('DEMO_MODEL', 'ollama llama3.2:3b')}]")
    COMENZI[cmd]()
