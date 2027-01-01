# agents/ghid_v4.py
# Ghid v4 — Function Calling nativ Groq pe catalogul MINAC
# Laboratorul 4 — MVMOD.2.1.02 | Universitatea Ovidius Constanța

import json
from collections import Counter
import sys
from pathlib import Path

# Adăugăm folderul agents/ în sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Reutilizăm funcțiile din laboratoarele anterioare
from ghid_v1 import search_catalog, ARTIFACTS, BUILDINGS, _format_artifact
from ghid_v2 import classify_artifact
# Reutilizăm și implementările Python ale tools-urilor din ghid_v3
from ghid_v3 import search_artifacts, get_artifact_details, list_by_type, get_building_info

# Importăm clientul configurat din config.py
from config import client, MODEL_TEXT

print("[ghid_v4] Module încărcate. Agent Function Calling MINAC pornit.")


# ─────────────────────────────────────────────────────────────────────────────
# SCHEMA TOOLS ÎN FORMAT GROQ (JSON Schema)
# ─────────────────────────────────────────────────────────────────────────────
# Trimitem această schemă la Groq — API-ul o folosește pentru a ghida LLM-ul
# să apeleze tools-urile corect și cu tipurile de argumente declarate.

# Tipurile care există efectiv în catalog (câmpul 'tip' din artefacte.json):
# bijuterie, bronz, ceramica, inscriptie, moneda, piatra, sticla
TIPURI_CATALOG = sorted({a["tip"] for a in ARTIFACTS})

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_artifacts",
            "description": (
                "Caută artefacte în catalogul MINAC după un termen de căutare. "
                "Folosiți pentru întrebări generale despre tipuri de artefacte, "
                "culturi, perioade sau locuri de proveniență."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Termenul de căutare — poate fi un tip de artefact "
                            "(amforă, kylix), o cultură (elenistică, romană), "
                            "o locație (Histria, Tomis) sau orice alt termen relevant."
                        ),
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_artifact_details",
            "description": (
                "Returnează detalii complete despre un artefact după ID-ul său exact. "
                "Folosiți după ce ați găsit un ID cu search_artifacts. "
                "ID-urile au forma 'ARH-001', 'MON-003', 'INS-002' etc."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "artifact_id": {
                        "type": "string",
                        "description": (
                            "ID-ul exact al artefactului, ex: 'ARH-001'. "
                            "Formatul: 3 litere majuscule, liniuță, 3 cifre."
                        ),
                    }
                },
                "required": ["artifact_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_by_type",
            "description": (
                "Listează TOATE artefactele unei categorii de material din catalog. "
                "Categoriile sunt materiale, nu forme: o statuetă poate fi 'piatra' "
                "sau 'ceramica'. Pentru forme sau obiecte (statuetă, amforă, opaiț) "
                "folosiți search_artifacts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "artifact_type": {
                        "type": "string",
                        "description": (
                            "Categoria de material, exact una dintre: "
                            + ", ".join(TIPURI_CATALOG) + "."
                        ),
                        # Enum-ul vine din date, nu e scris de mână: dacă apare un tip
                        # nou în artefacte.json, schema se actualizează singură.
                        # Enum-ul GHIDEAZĂ modelul; nu garantează că valoarea primită
                        # e în listă (vezi Pasul 1) — o verificăm în cod.
                        "enum": TIPURI_CATALOG,
                    }
                },
                "required": ["artifact_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_building_info",
            "description": (
                "Returnează informații despre monumente și situri arhitecturale. "
                "Folosiți pentru întrebări despre: Histria, Tomis, Adamclisi, "
                "Tropaeum Traiani, Cetatea Capidava, Dinogetia sau alte monumente."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "building_name": {
                        "type": "string",
                        "description": (
                            "Numele monumentului sau sitului arhitectural, "
                            "ex: 'Histria', 'Adamclisi', 'Tomis', 'Capidava'."
                        ),
                    }
                },
                "required": ["building_name"],
            },
        },
    },
]

def get_collection_stats() -> str:
    """Returnează numărul de artefacte, distribuția pe tipuri și monumentele."""
    counts = Counter(artifact.get("tip", "necunoscut") for artifact in ARTIFACTS)
    lines = [f"  {kind}: {count}" for kind, count in sorted(counts.items())]
    return (f"Total artefacte: {len(ARTIFACTS)}\n"
            + "Distribuție pe tipuri:\n" + "\n".join(lines)
            + f"\nTotal monumente: {len(BUILDINGS)}")


# Instrumentul nu are parametri: modelul transmite un obiect JSON gol.
TOOLS_SCHEMA.append({
    "type": "function",
    "function": {
        "name": "get_collection_stats",
        "description": "Afișează numărul de artefacte, distribuția lor pe tipuri și numărul de monumente.",
        "parameters": {"type": "object", "properties": {}},
    },
})

# Mapăm numele tools-urilor la funcțiile Python corespunzătoare
TOOL_FUNCTIONS = {
    "search_artifacts":    search_artifacts,
    "get_artifact_details": get_artifact_details,
    "list_by_type":        list_by_type,
    "get_building_info":   get_building_info,
    "get_collection_stats": get_collection_stats,
}


# ─────────────────────────────────────────────────────────────────────────────
# AGENTUL CU FUNCTION CALLING NATIV
# ─────────────────────────────────────────────────────────────────────────────

def run_fc_agent(question: str, max_steps: int = 8, verbose: bool = True) -> str:
    """
    Agent cu Function Calling nativ Groq pentru ghidul MINAC.

    Diferența față de ghid_v3 (ReAct manual):
    - Nu mai cerem LLM-ului să genereze JSON liber.
    - Trimitem TOOLS_SCHEMA la Groq; API-ul returnează `tool_calls` structurate.
    - Fiecare tool_call are: id, function.name, function.arguments (JSON string).
    - Adăugăm rezultatele cu role="tool" și tool_call_id corespunzător.
    - Bucla se oprește când finish_reason == "stop" (LLM nu mai vrea tools).

    Returnează string-ul cu răspunsul final al LLM-ului.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "Ești ghidul digital al Muzeului de Istorie Națională și Arheologie "
                "Constanța (MINAC). Răspunzi în română. "
                "Folosești instrumentele disponibile pentru a căuta informații precise "
                "din catalogul muzeului înainte de a formula un răspuns. "
                "Nu inventa informații — bazează-te întotdeauna pe datele din catalog."
            ),
        },
        {"role": "user", "content": question},
    ]

    if verbose:
        print(f"\n{'═' * 62}")
        print(f"ÎNTREBARE: {question}")
        print('═' * 62)

    for step in range(1, max_steps + 1):
        # ── Apel Groq cu schema tools-urilor ─────────────────────────────────
        response = client.chat.completions.create(
            model=MODEL_TEXT,
            messages=messages,
            tools=TOOLS_SCHEMA,          # schema declarată mai sus
            tool_choice="auto",          # "auto": LLM decide dacă și ce tool să apeleze
            temperature=0.1,
            max_tokens=1024,
        )

        choice = response.choices[0]

        # ── Răspuns final (LLM nu mai vrea să apeleze tools) ─────────────────
        if choice.finish_reason == "stop":
            final_answer = choice.message.content or "Niciun răspuns furnizat."
            if verbose:
                print(f"\n✓ Răspuns final (pas {step}):\n  {final_answer}")
            return final_answer

        # ── LLM vrea să apeleze unul sau mai multe tools ──────────────────────
        if choice.finish_reason == "tool_calls" and choice.message.tool_calls:
            # Adăugăm mesajul LLM-ului (cu tool_calls) în istoricul conversației
            # Trebuie adăugat ÎNAINTE de rezultatele tools-urilor
            messages.append(choice.message)

            # Procesăm fiecare tool_call (pot fi mai multe simultan)
            for tool_call in choice.message.tool_calls:
                func_name = tool_call.function.name
                # Argumentele vin ca JSON string — parsăm în dict Python
                try:
                    func_args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    func_args = {}

                if verbose:
                    print(f"\nPas {step} — Tool: {func_name}({json.dumps(func_args, ensure_ascii=False)})")

                # Executăm funcția Python corespunzătoare
                if func_name in TOOL_FUNCTIONS:
                    result_str = TOOL_FUNCTIONS[func_name](**func_args)
                else:
                    result_str = f"Eroare: instrumentul '{func_name}' nu este definit."

                if verbose:
                    preview = result_str[:200] + ("..." if len(result_str) > 200 else "")
                    print(f"  Rezultat: {preview}")

                # Adăugăm rezultatul cu role="tool" și tool_call_id corespunzător
                # tool_call_id leagă rezultatul de apelul specific (important când sunt mai multe)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result_str,
                })
        else:
            # finish_reason neașteptat — oprim
            break

    return f"Limita de {max_steps} pași atinsă fără răspuns final."


# ─────────────────────────────────────────────────────────────────────────────
# COMPARAȚIE DIRECTĂ: ghid_v3 (ReAct) vs. ghid_v4 (Function Calling)
# ─────────────────────────────────────────────────────────────────────────────

def compare_v3_vs_v4(question: str) -> None:
    """
    Rulează aceeași întrebare cu ghid_v3 (ReAct manual) și ghid_v4 (FC nativ).
    Afișează ambele răspunsuri pentru comparație.
    """
    import time
    # Importăm run_react_agent din ghid_v3
    from ghid_v3 import run_react_agent

    print(f"\n{'─' * 62}")
    print(f"ÎNTREBARE: {question}")
    print('─' * 62)

    # ghid_v3 — ReAct manual
    t0 = time.perf_counter()
    answer_v3 = run_react_agent(question, max_steps=5, verbose=False)
    time_v3 = time.perf_counter() - t0
    print(f"\nghid_v3 (ReAct manual, {time_v3:.2f}s):\n  {answer_v3}")

    # ghid_v4 — Function Calling nativ
    t0 = time.perf_counter()
    answer_v4 = run_fc_agent(question, max_steps=8, verbose=False)
    time_v4 = time.perf_counter() - t0
    print(f"\nghid_v4 (FC nativ, {time_v4:.2f}s):\n  {answer_v4}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 62)
    print("  Ghid Digital MINAC — Versiunea 4 (Function Calling nativ)")
    print("  Muzeul de Istorie Națională și Arheologie Constanța")
    print("=" * 62)

    # 1. Testăm agentul ghid_v4 cu întrebări care necesită mai mulți pași
    test_questions = [
        "Ce statistici are colecția MINAC?",
        # Un tool: căutare directă
        "Ce amfore grecești există în colecția MINAC?",
        # Două tools: căutare + detalii
        "Găsește o inscripție latină din colecție și descrie-o în detaliu.",
        # Două tools: tip + monument
        "Câte monede are muzeul și ce știi despre cetatea Histria?",
        # Trei tools: căutare → detalii → monument
        "Caută un artefact din bronz de la Tomis, arată detaliile sale și spune-mi ce știi despre Tomis.",
        # Test descriere + enum: „statuetă” nu e categorie în catalog
        "Listează toate statuetele din colecție și clasifică-le pe epoci.",
    ]

    for q in test_questions:
        result = run_fc_agent(q, max_steps=8, verbose=True)
        print(f"\nRăspuns: {result}")
        print("\n" + "─" * 62 + "\n")

    # 2. Comparăm ghid_v3 vs. ghid_v4 pe două întrebări
    print("\n" + "=" * 62)
    print("  COMPARAȚIE: ghid_v3 (ReAct) vs. ghid_v4 (Function Calling)")
    print("=" * 62)

    comparison_questions = [
        "Ce monede romane există în colecție?",
        "Descrie un artefact elenistic din Histria.",
    ]

    for q in comparison_questions:
        compare_v3_vs_v4(q)

    print("\n" + "=" * 62)
    print("CONCLUZIE — ghid_v3 (ReAct manual) vs. ghid_v4 (FC nativ):\n")
    print("  ghid_v3 (ReAct manual):")
    print("    + Funcționează cu orice LLM care înțelege JSON")
    print("    + Controlul complet asupra formatului răspunsului")
    print("    - Parsare manuală, fragilă la erori de format")
    print("    - LLM poate genera JSON invalid sau acțiuni inexistente\n")
    print("  ghid_v4 (Function Calling nativ):")
    print("    + Cererea vine structurată în tool_calls — fără JSON liber de parsat")
    print("    + Schema cu enum ghidează modelul spre valori valide")
    print("    - Enum-ul nu e impus: valorile se validează tot în cod")
    print("    + Multiple tools apelate simultan în același pas")
    print("    + Mai puțin cod Python de întreținut")
    print("    - Funcționează numai cu provideri care suportă Function Calling (Groq, OpenAI)")
    print("    - Necesită definirea schemei JSON pentru fiecare tool\n")
    print("  RECOMANDAT: ghid_v4 în producție, ghid_v3 pentru înțelegerea mecanismului.")
    print("=" * 62)