# agents/ghid_v5.py
# Ghid v5 — RAG pe catalogul MINAC: căutare după sens, prag, gardă, surse din metadate,
# memorie episodică între sesiuni.
# Laboratorul 5 — MVMOD.2.1.02 | Universitatea Ovidius Constanța
#
# Rulare (din folderul twin_muzeu/):
#   uv run agents/ghid_v5.py                 # conversație (memorie episodică în jurnal.jsonl)
#   uv run agents/ghid_v5.py --compare       # fără context vs. ghid_v1 (cuvinte) vs. ghid_v5 (sens)
#   uv run agents/ghid_v5.py --index         # reindexare forțată (după ce modificați date/)
#   uv run agents/ghid_v5.py "Ce știi despre Histria?"

import sys
from pathlib import Path

# Rădăcina proiectului în sys.path: importăm config.py și pachetul memory/
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import memory.rag as rag
from memory.episodic import EpisodicMemory
from config import client, MODEL_TEXT

SYSTEM_PROMPT = (
    "Ești ghidul virtual al MINAC (Muzeul de Istorie Națională și Arheologie Constanța). "
    "Răspunzi în română, EXCLUSIV pe baza contextului furnizat. După fiecare fapt "
    "citezi sursa: [ID]. Dacă informația nu apare în context, spui: "
    "„Nu dețin informații despre acest subiect în catalogul MINAC.”"
)

# Mesajul fix al gărzii: îl întoarce CODUL, fără apel la model (C05, slide-urile 32–33)
RASPUNS_FARA_DATE = "Nu dețin informații despre acest subiect în catalogul MINAC."


# ─────────────────────────────────────────────────────────────────────────────
# AGENTUL RAG: retrieval → prag → generare → surse
# ─────────────────────────────────────────────────────────────────────────────

def answer_with_rag(question: str, k: int = 3, prag: float = rag.PRAG_RELEVANTA,
                    istoric: str = "", interogare: str | None = None,
                    verbose: bool = True) -> tuple[str, list[str]]:
    """
    Răspunde la o întrebare despre MINAC folosind RAG.

    Args:
        question:   întrebarea vizitatorului
        k:          câte fragmente cerem de la ChromaDB
        prag:       similaritatea minimă pentru ca un fragment să intre în prompt
        istoric:    episoade anterioare (din EpisodicMemory), adăugate în system prompt
        interogare: textul căutat în ChromaDB, dacă diferă de întrebare
                    (la întrebările de continuare — vezi chat_loop)
        verbose:    afișează fragmentele găsite și scorurile lor

    Returns:
        (răspunsul cu lista de surse, ID-urile fragmentelor folosite)
    """
    # 1. Retrieval — ChromaDB întoarce MEREU k rezultate, relevante sau nu
    interogare = interogare or question
    chunks = rag.search(interogare, n_results=k)
    relevante = [c for c in chunks if c["similarity"] >= prag]

    if verbose:
        print(f"\n[RAG] Fragmente găsite pentru: «{interogare}»")
        for c in chunks:
            marcaj = "✓" if c["similarity"] >= prag else f"✗ sub prag {prag}"
            print(f"  [{c['similarity']}] {c['id']} — {c['metadata']['nume'][:55]}  {marcaj}")

    # Garda din cod: fără fragmente peste prag, modelul NU este apelat.
    # Regula din prompt („spune Nu dețin informații”) nu ajunge: la test, llama3.2:3b
    # a inventat un meniu de cafenea chiar cu context gol (C05, slide-ul 32).
    if not relevante:
        return RASPUNS_FARA_DATE, []

    # 2. Augmentare — fragmentele numerotate cu ID, plus episoadele anterioare (dacă există)
    system = SYSTEM_PROMPT
    if istoric:
        system += "\n\nEpisoade anterioare cu acest vizitator (pentru întrebări de continuare):\n" + istoric
    prompt = f"Context:\n{rag.get_context(relevante)}\n\nÎntrebare: {question}"

    # 3. Generare — temperatură mică: răspuns factual, fidel contextului
    response = client.chat.completions.create(
        model=MODEL_TEXT,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=1024,   # gpt-oss-120b consumă o parte din tokeni pe raționamentul intern
    )
    text = (response.choices[0].message.content or "").strip()
    if not text:
        text = "(Modelul nu a întors text. Reîncercați întrebarea.)"

    # 4. Sursele le scrie codul, din metadatele fragmentelor trimise —
    #    modelul nu le citează sigur și poate cita ID-uri inexistente (C05, slide-ul 34)
    return f"{text}\n\n{rag.format_sources(relevante)}", [c["id"] for c in relevante]


# ─────────────────────────────────────────────────────────────────────────────
# COMPARAȚIE: fără context vs. ghid_v1 (cuvinte) vs. ghid_v5 (sens)
# ─────────────────────────────────────────────────────────────────────────────

def compare(question: str) -> None:
    """Aceeași întrebare, trei variante — ca experimentul din C05 (slide-urile 7 și 31)."""
    from config import llm                       # apel simplu, fără niciun context
    sys.path.insert(0, str(ROOT / "agents"))
    from ghid_v1 import answer_question          # context găsit prin căutare după cuvinte

    linie = "─" * 62
    print(f"\n{'═' * 62}\nÎNTREBARE: {question}\n{'═' * 62}")
    print(f"\n>>> Fără context (doar ce „știe” modelul):\n{linie}")
    print(llm(question))
    print(f"\n>>> ghid_v1 — căutare după cuvinte în artefacte.json:\n{linie}")
    try:
        print(answer_question(question))
    except Exception as e:
        print(f"[Eroare ghid_v1: {e}]")
    print(f"\n>>> ghid_v5 — RAG (căutare după sens, prag, surse):\n{linie}")
    raspuns, _ = answer_with_rag(question, verbose=True)
    print(f"\n{raspuns}")


# ─────────────────────────────────────────────────────────────────────────────
# CONVERSAȚIE CU MEMORIE EPISODICĂ
# ─────────────────────────────────────────────────────────────────────────────

def chat_loop() -> None:
    """Buclă interactivă; la pornire citește ultimele episoade, după fiecare răspuns scrie unul."""
    memorie = EpisodicMemory()
    istoric = memorie.format_recent(5)
    anterioare = memorie.load_recent(1)
    ultima_intrebare = anterioare[-1]["context"] if anterioare else ""

    print("\n=== Ghid Virtual MINAC v5 (RAG + memorie episodică) ===")
    if istoric:
        print(f"Episoade anterioare încărcate din {memorie.path.name}:\n{istoric}")
    print("Tastați întrebarea sau 'exit' pentru ieșire.\n")

    while True:
        try:
            q = input("Vizitator: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit", "ieșire"}:
            break
        # Episoadele din system prompt NU ajută căutarea: „Unde le pot vedea?”, căutată
        # singură, găsește o piesă oarecare. La o întrebare scurtă de continuare
        # (cel mult 5 cuvinte), căutăm împreună cu întrebarea anterioară.
        interogare = f"{ultima_intrebare} {q}" if ultima_intrebare and len(q.split()) <= 5 else q
        raspuns, surse = answer_with_rag(q, istoric=istoric, interogare=interogare)
        print(f"\nGhid: {raspuns}\n")
        # Salvăm întrebarea și ce am găsit — nu tot textul răspunsului
        memorie.save(action="answer_with_rag", result=", ".join(surse) or "fără date", context=q)
        istoric = memorie.format_recent(5)
        ultima_intrebare = q


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")   # diacriticele în terminalul Windows
    sys.stdin.reconfigure(encoding="utf-8")    # și la citire, când intrarea vine dintr-un fișier

    print("=== Inițializare colecție ChromaDB MINAC ===")
    rag.create_collection(force="--index" in sys.argv)   # nu reindexează dacă indexul e la zi

    if "--compare" in sys.argv:
        intrebari_test = [
            "Ce instrumente medicale romane are muzeul?",
            "Ce privilegii a acordat Mircea cel Bătrân negustorilor din Chilia?",
            "Ce știi despre cetatea Histria?",
            "Ce mâncare se servește la cafeneaua muzeului?",   # nu e în catalog → garda
        ]
        for q in intrebari_test:
            compare(q)
    elif "--chat" in sys.argv or len(sys.argv) == 1 or sys.argv[1:] == ["--index"]:
        chat_loop()
    else:
        q = " ".join(a for a in sys.argv[1:] if not a.startswith("--"))
        raspuns, _ = answer_with_rag(q)
        print(f"\n{raspuns}")
