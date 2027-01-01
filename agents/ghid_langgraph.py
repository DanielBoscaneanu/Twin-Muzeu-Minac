# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "langgraph==1.2.24",
#     "langgraph-checkpoint-sqlite==3.1.3",
#     "langchain-core==1.8.5",
#     "langchain-ollama==1.2.0",
#     "langchain-groq==1.2.1",
#     "python-dotenv",
#     "groq",
#     "openai",
# ]
# ///
# agents/ghid_langgraph.py
# Ghid MINAC v7 — LangGraph StateGraph cu checkpoint-uri SQLite.
# Turul virtual al MINAC: agentul navighează între săli, ține minte artefactele
# prezentate, iar conversația persistă între mesaje pentru același thread_id.
# Laboratorul 7 — MVMOD.2.1.02 | Universitatea Ovidius Constanța
#
# Rulare (din folderul twin_muzeu/):
#   uv run agents/ghid_langgraph.py            # graful + demo cu 3 mesaje (la fel ca --demo)
#   uv run agents/ghid_langgraph.py --demo
#   uv run agents/ghid_langgraph.py --chat     # tur interactiv
#
# Trei detalii de proiectare (explicate în L07, „Concepte cheie”, și în C07, slide-urile 27, 31–32):
#   1. run_tour trimite valorile inițiale ale turului doar la primul mesaj al unui thread;
#      altfel ele ar înlocui sala curentă și artefactele salvate în checkpoint.
#   2. La limita de pași, graful trece printr-un nod de rezervă cu mesaj fix,
#      în loc să se oprească pe un AIMessage cu tool_calls și content gol.
#   3. Căutarea citește câmpurile reale ale catalogului (denumire, subtip, cultura ...)
#      și ignoră cuvintele scurte („de”, „din”), care potriveau orice fișă.

import atexit
import json
import sqlite3
import operator
import re
import unicodedata
import os
import sys
from pathlib import Path
from typing import Annotated, TypedDict

sys.stdout.reconfigure(encoding="utf-8")   # diacriticele în terminalul Windows

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

# ─── rădăcina proiectului ─────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import LLM_PROVIDER   # config.py încarcă și .env (GROQ_API_KEY)

# ─── configurare LLM LangChain ────────────────────────────────────────────────
if LLM_PROVIDER == "groq":
    from langchain_groq import ChatGroq
    llm = ChatGroq(
        api_key=os.environ.get("GROQ_API_KEY", ""),
        model="openai/gpt-oss-120b",
        temperature=0.2,
    )
else:
    # ChatOllama din langchain-ollama: suportă bind_tools (cel din langchain_community nu)
    from langchain_ollama import ChatOllama
    llm = ChatOllama(model="llama3.2:3b", temperature=0.2, num_ctx=8192)

MAX_PASI = 10   # apeluri LLM per mesaj al vizitatorului


# ─── starea completă a turului ────────────────────────────────────────────────

class AgentState(TypedDict):
    """
    Starea persistentă a turului virtual MINAC.

    Câmpuri:
        messages: istoricul conversației — Annotated[list, operator.add] înseamnă
                  că la fiecare pas mesajele NOI se ADAUGĂ la cele existente.
        current_room: sala curentă în care se află vizitatorul
        artifacts_viewed: ID-urile artefactelor prezentate în acest tur
                  (listă FĂRĂ reducer: nodul întoarce lista veche + cele noi)
        iteration: contor de pași pentru mesajul curent — evită buclele infinite
    """
    messages: Annotated[list, operator.add]
    current_room: str
    visited_rooms: list[str]
    artifacts_viewed: list[str]
    iteration: int


# ─── date MINAC ───────────────────────────────────────────────────────────────

def _load_artefacte() -> list[dict]:
    path = ROOT / "date" / "artefacte.json"
    return json.loads(path.read_text(encoding="utf-8"))


# Harta muzeu: sală → perioadă asociată
SALI_MUZEU = {
    "Sala Greacă": "greacă",
    "Sala Romană": "romană",
    "Sala Elenistică": "elenistică",
    "Sala Medievală": "medievală",
    "Sala Preistorică": "preistorică",
    "Sala Monetară": "monede",
    "Sala Lapidarium": "inscripții",
}

TRASEU_TUR = ["Sala Greacă", "Sala Elenistică", "Sala Romană", "Sala Medievală", "Sala Monetară"]


# ─── tools LangChain ──────────────────────────────────────────────────────────

@tool
def search_catalog_lc(query: str) -> str:
    """
    Caută artefacte în catalogul MINAC după cuvinte cheie.
    Returnează ID, denumire, perioadă și proveniență pentru fiecare rezultat.

    Args:
        query: cuvinte cheie (tip obiect, material, proveniență, perioadă)
    """
    artefacte = _load_artefacte()
    # Câmpurile reale ale catalogului (denumire, nu „nume”) și doar cuvinte de cel
    # puțin 4 litere, comparate după primele 5 („medicale” → „medic”), ca în C06.
    # Fără filtru, „de” sau „din” ar potrivi orice fișă.
    radacini = [w[:5] for w in query.lower().split() if len(w) >= 4]
    scoruri = []
    for a in artefacte:
        text = " ".join([
            a.get("denumire", ""), a.get("subtip", ""), a.get("tip", ""), a.get("cultura", ""),
            a.get("perioada", ""), a.get("provenienta", ""), a.get("material", ""),
        ]).lower()
        scor = sum(r in text for r in radacini)
        if scor:
            scoruri.append((scor, a))

    if not scoruri:
        return f"Niciun artefact găsit pentru '{query}'."

    found = [a for _, a in sorted(scoruri, key=lambda x: -x[0])]
    linii = [f"Rezultate căutare '{query}' ({len(found)} artefacte):"]
    for a in found[:6]:
        linii.append(
            f"  {a['id']}: {a['denumire']} | {a.get('perioada', '?')} | {a.get('provenienta', '?')}"
        )
    return "\n".join(linii)


@tool
def get_details_lc(artifact_id: str) -> str:
    """
    Returnează fișa completă a unui artefact din catalogul MINAC.
    Folosește ID-ul exact returnat de search_catalog_lc.

    Args:
        artifact_id: ID exact al artefactului, așa cum apare în rezultatele căutării
    """
    artefacte = _load_artefacte()
    artifact_id_upper = artifact_id.strip().upper()

    for a in artefacte:
        if a["id"].upper() == artifact_id_upper:
            linii = [f"Fișa artefactului {a['id']}:"]
            for k, v in a.items():
                if k != "id" and v:
                    linii.append(f"  {k}: {v}")
            return "\n".join(linii)

    return f"Artefactul '{artifact_id}' nu există în catalog."


@tool
def change_room(destination: str) -> str:
    """
    Mută vizitatorul într-o altă sală a muzeului.
    Săli disponibile: Sala Greacă, Sala Elenistică, Sala Romană,
    Sala Medievală, Sala Monetară, Sala Preistorică, Sala Lapidarium.

    Args:
        destination: numele exact al sălii destinație
    """
    sali_disponibile = list(SALI_MUZEU.keys())
    destination = destination.strip()
    if not destination:
        return "Precizați sala în care doriți să mergeți."

    # potrivire parțială (toleranță la erori de tastare)
    for sala in sali_disponibile:
        if destination.lower() in sala.lower() or sala.lower() in destination.lower():
            return (
                f"V-ați mutat în {sala}. "
                f"Această sală conține artefacte din perioada {SALI_MUZEU[sala]}. "
                f"Pot să vă prezint obiectele expuse sau puteți întreba despre un artefact specific."
            )

    return (
        f"Sala '{destination}' nu există în MINAC. "
        f"Săli disponibile: {', '.join(sali_disponibile)}"
    )


@tool
def search_inscriptions_lc(keyword: str) -> str:
    """Caută un cuvânt sau nume în inscripțiile din catalogul MINAC.

    Args:
        keyword: Cuvântul căutat, de exemplu Zeus; fără el se afișează toate inscripțiile.
    """
    def normalize(text: str) -> str:
        return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))

    text = (ROOT / "date" / "inscriptii.txt").read_text(encoding="utf-8")
    parts = re.split(r"^=== (INS-\d{3}) ===.*$", text, flags=re.MULTILINE)
    query = normalize(keyword.strip())
    results = [(parts[i], parts[i + 1].strip()) for i in range(1, len(parts), 2)
               if not query or query in normalize(parts[i + 1])]
    if not results:
        return f"Nu am găsit inscripții pentru '{keyword}'."
    return f"Inscripții găsite: {len(results)}\n\n" + "\n\n".join(
        f"[{identifier}] {content}" for identifier, content in results
    )


# Instrumentele sunt legate de model și executate în nodul tools.
TOOLS = [search_catalog_lc, get_details_lc, change_room, search_inscriptions_lc]


# ─── noduri graf ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = SystemMessage(content="""Ești ghidul virtual al MINAC — Muzeul de Istorie Națională
și Arheologie Constanța. Conduci turul virtual al vizitatorului prin muzeu.

Săli disponibile: Sala Greacă, Sala Elenistică, Sala Romană, Sala Medievală, Sala Monetară, Sala Preistorică, Sala Lapidarium.
Pentru inscripții folosește search_inscriptions_lc; pentru toate folosește keyword gol.

Reguli:
- Folosești tools pentru a accesa catalogul real — nu inventa artefacte.
- Când prezinți un artefact, menționează ID-ul exact din catalog.
- Sugerezi proactiv trecerea la sala următoare când vizita curentei săli se încheie.
- Răspunzi în română, cu entuziasm educativ și detalii istorice relevante.
- Amintești vizitatorului ce săli a vizitat deja și ce urmează.""")

llm_with_tools = llm.bind_tools(TOOLS)


def agent_node(state: AgentState) -> dict:
    """
    Nodul principal: LLM primește starea și decide dacă apelează un tool
    sau formulează răspunsul final pentru vizitator.
    """
    # Construim contextul de stare ca mesaj de sistem suplimentar
    context_msg = SystemMessage(content=(
        f"Stare curentă tur: sala '{state['current_room']}' | "
        f"Săli vizitate: {state.get('visited_rooms', []) or 'niciuna încă'} | "
        f"Artefacte prezentate: {state['artifacts_viewed'] or 'niciunul încă'} | "
        f"Pas {state['iteration'] + 1}/{MAX_PASI}"
    ))

    all_messages = [SYSTEM_PROMPT, context_msg] + state["messages"]
    response = llm_with_tools.invoke(all_messages)

    # O cerere de tool nu înseamnă că tool-ul a fost executat cu succes.
    return {"messages": [response], "iteration": state["iteration"] + 1}



def rezerva_node(state: AgentState) -> dict:
    """
    Limita de pași atinsă. Răspundem fiecărui tool_call rămas
    (istoricul thread-ului rămâne valid pentru mesajul următor) și dăm un mesaj fix.
    """
    last_msg = state["messages"][-1]
    raspunsuri = [
        ToolMessage(content="Neexecutat: limita de pași a fost atinsă.", tool_call_id=tc["id"])
        for tc in last_msg.tool_calls
    ]
    final = AIMessage(content=(
        "Îmi pare rău, nu am reușit să găsesc răspunsul în catalogul MINAC. "
        "Puteți reformula întrebarea sau întreba despre o altă sală."
    ))
    return {"messages": raspunsuri + [final]}


def should_continue(state: AgentState) -> str:
    """
    Muchie condițională: continuăm execuția sau ne oprim?

    Logica:
    - fără tool_calls → LLM a dat răspunsul final → END
    - tool_calls, dar limita de pași atinsă → nodul de rezervă (mesaj fix)
    - altfel → execută tools și revino la agent
    """
    last_msg = state["messages"][-1]

    if not getattr(last_msg, "tool_calls", None):
        return "stop"

    if state["iteration"] >= MAX_PASI:
        return "rezerva"   # protecție împotriva buclelor infinite, fără răspuns gol

    return "use_tools"


# ─── construire și compilare graf ─────────────────────────────────────────────

tool_node = ToolNode(TOOLS)


def execute_tools_node(state: AgentState) -> dict:
    """Execută instrumentele și înregistrează doar efectele lor reușite."""
    result = tool_node.invoke(state)
    calls = {call["id"]: call for call in state["messages"][-1].tool_calls}
    room = state["current_room"]
    rooms = list(state.get("visited_rooms", []))
    artifacts = list(state["artifacts_viewed"])
    valid_ids = {item["id"].upper() for item in _load_artefacte()}
    for message in result.get("messages", []):
        call = calls.get(message.tool_call_id)
        if not call or getattr(message, "status", "success") != "success":
            continue
        args = call.get("args", {})
        if call["name"] == "change_room" and isinstance(args.get("destination"), str):
            destination = args["destination"].strip().casefold()
            if destination and str(message.content).startswith("V-ați mutat în "):
                for name in SALI_MUZEU:
                    if destination in name.casefold() or name.casefold() in destination:
                        room = name
                        if name not in rooms:
                            rooms.append(name)
                        break
        elif call["name"] == "get_details_lc" and isinstance(args.get("artifact_id"), str):
            identifier = args["artifact_id"].strip().upper()
            if identifier in valid_ids and str(message.content).startswith(f"Fișa artefactului {identifier}:"):
                if identifier not in artifacts:
                    artifacts.append(identifier)
    return {"messages": result.get("messages", []), "current_room": room,
            "visited_rooms": rooms, "artifacts_viewed": artifacts}

workflow = StateGraph(AgentState)

# adăugare noduri
workflow.add_node("agent", agent_node)
workflow.add_node("tools", execute_tools_node)
workflow.add_node("rezerva", rezerva_node)

# punct de intrare
workflow.set_entry_point("agent")

# muchii condiționale: agent → tools, rezerva sau END
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "use_tools": "tools",
        "rezerva": "rezerva",
        "stop": END,
    },
)

# tools returnează întotdeauna la agent; rezerva încheie mesajul
workflow.add_edge("tools", "agent")
workflow.add_edge("rezerva", END)

# Baza SQLite păstrează checkpoint-urile și după închiderea procesului.
# Variabila opțională permite teste izolate, fără a atinge tururile utilizatorilor.
CHECKPOINT_DB = Path(os.environ.get("MINAC_CHECKPOINT_DB", str(ROOT / ".langgraph" / "tururi_l07.sqlite3")))
CHECKPOINT_DB.parent.mkdir(parents=True, exist_ok=True)
_sqlite_connection = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
atexit.register(_sqlite_connection.close)
memory = SqliteSaver(_sqlite_connection)
app = workflow.compile(checkpointer=memory)


# ─── funcția publică de tur ───────────────────────────────────────────────────

def run_tour(user_input: str, thread_id: str = "vizitator_01") -> str:
    """
    Continuă sau începe turul virtual MINAC pentru un vizitator.

    Args:
        user_input: mesajul vizitatorului (întrebare, comandă navigare etc.)
        thread_id: ID unic per vizitator — SqliteSaver ține starea separată

    Returns:
        Răspunsul ghidului virtual.
    """
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 2 * MAX_PASI + 5}

    # Intrarea lui invoke trece prin reducer-i ca orice actualizare, deci
    # cheile fără reducer (current_room, artifacts_viewed) ar fi ÎNLOCUITE la fiecare mesaj.
    # Trimitem valorile inițiale doar la primul mesaj; iteration se resetează mereu
    # (limita de pași e pe mesaj).
    intrare = {"messages": [HumanMessage(content=user_input)], "iteration": 0}
    if not app.get_state(config).values:
        intrare |= {"current_room": "Intrare", "visited_rooms": [], "artifacts_viewed": []}

    result = app.invoke(intrare, config=config)
    # ultimul mesaj al agentului
    return result["messages"][-1].content


def get_tour_summary(thread_id: str = "vizitator_01") -> str:
    """Returnează un rezumat al turului: sala curentă și artefactele vizitate."""
    config = {"configurable": {"thread_id": thread_id}}
    state = app.get_state(config)
    if not state or not state.values:
        return "Niciun tur activ pentru acest vizitator."

    vals = state.values
    artefacte = vals.get("artifacts_viewed", [])
    sala = vals.get("current_room", "?")
    return (
        f"Stare tur '{thread_id}':\n"
        f"  Sala curentă: {sala}\n"
        f"  Săli vizitate: {', '.join(vals.get('visited_rooms', [])) or 'niciuna'}\n"
        f"  Artefacte prezentate ({len(artefacte)}): {', '.join(artefacte) or 'niciunul'}\n"
        f"  Mesaje schimbate: {len(vals.get('messages', []))}"
    )


# ─── vizualizare graf + demo ──────────────────────────────────────────────────

def show_graph() -> None:
    """Afișează graful în format Mermaid — lipiți în https://mermaid.live"""
    try:
        cod_mermaid = app.get_graph().draw_mermaid()
        print("=== Graf LangGraph — MINAC Tour (Mermaid) ===")
        print(cod_mermaid)
    except Exception as e:
        print(f"Vizualizare indisponibilă: {e}")


def demo_checkpointing() -> None:
    """
    Demonstrație: 3 întrebări secvențiale pentru același vizitator.
    Agentul ține minte sala curentă și ce a prezentat anterior.
    """
    VISITOR = "vizitator_demo_01"
    print(f"\n{'='*65}")
    print("DEMO CHECKPOINTING — MINAC Tour")
    print(f"Vizitator: {VISITOR}")
    print('='*65)

    conversatie = [
        "Bună ziua! Vreau să vizitez muzeul. Cu ce sală recomandați să încep?",
        "Interesant! Ce artefacte grecești pot vedea în Sala Greacă?",
        "Vreau să trec la Sala Romană. Ce piese importante există acolo?",
    ]

    for i, mesaj in enumerate(conversatie, 1):
        print(f"\n[{i}] VIZITATOR: {mesaj}")
        raspuns = run_tour(mesaj, thread_id=VISITOR)
        print(f"    GHID: {raspuns[:300]}{'...' if len(raspuns) > 300 else ''}")
        print("    " + get_tour_summary(VISITOR).replace("\n", "\n    "))


if __name__ == "__main__":
    show_graph()

    if "--demo" in sys.argv or len(sys.argv) == 1:
        demo_checkpointing()

    elif "--chat" in sys.argv:
        # tur interactiv
        visitor_id = input("ID vizitator (Enter pentru 'vizitator_01'): ").strip() or "vizitator_01"
        print(f"\n=== Tur Virtual MINAC — Vizitator: {visitor_id} ===")
        print("Tastați 'stare' pentru rezumat, 'exit' pentru ieșire.\n")

        while True:
            try:
                msg = input("Vizitator: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not msg:
                continue
            if msg.lower() in {"exit", "quit"}:
                break
            if msg.lower() == "stare":
                print(get_tour_summary(visitor_id))
                continue

            raspuns = run_tour(msg, thread_id=visitor_id)
            print(f"Ghid: {raspuns}\n")

        print("\n--- Rezumat tur ---")
        print(get_tour_summary(visitor_id))
