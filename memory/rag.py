# memory/rag.py
# Memoria semantică a ghidului MINAC: indexare și căutare după sens în ChromaDB.
# Laboratorul 5 — MVMOD.2.1.02 | Universitatea Ovidius Constanța
#
# Rulare directă (din folderul twin_muzeu/):
#   uv run memory/rag.py            # (re)indexează și testează câteva căutări
#
# Modulul face exact pașii din cursul C05:
#   1. încarcă sursele (artefacte, clădiri, inscripții, documente) — o unitate = o fișă
#   2. calculează embeddings cu paraphrase-multilingual-MiniLM-L12-v2
#   3. le salvează într-o colecție ChromaDB persistentă (folderul .chromadb/)
#   4. caută cei mai apropiați k vectori și întoarce fragmentele cu similaritate

import json
import os
import re
import warnings
from pathlib import Path

# Dacă TensorFlow e instalat în același Python, transformers îl încarcă și afișează
# mesaje oneDNN / protobuf. Folosim doar PyTorch, deci îl dezactivăm.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore", message="Protobuf gencode version")

import chromadb
from sentence_transformers import SentenceTransformer

# Căi absolute față de rădăcina proiectului (twin_muzeu/), indiferent de unde rulăm
ROOT = Path(__file__).resolve().parent.parent
DATE_DIR = ROOT / "date"
CHROMA_DIR = ROOT / ".chromadb"

EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "minac_catalog"

# Pragul de relevanță din C05 (slide-urile 32–33): pe acest corpus și acest model,
# fragmentele relevante au similaritate ≥ 0.48, cele irelevante ≤ 0.36.
# Dacă schimbați modelul de embeddings sau datele, recalibrați pragul.
PRAG_RELEVANTA = 0.40


# ─────────────────────────────────────────────────────────────────────────────
# 1. ÎNCĂRCAREA SURSELOR — fiecare funcție întoarce o listă de unități:
#    {"id": ..., "text": ..., "metadata": {...}}
#    "text" se transformă în vector; "metadata" se întoarce la căutare (pentru surse).
# ─────────────────────────────────────────────────────────────────────────────

def _load_artefacte() -> list[dict]:
    """Un artefact din artefacte.json = o unitate de indexat."""
    artefacte = json.loads((DATE_DIR / "artefacte.json").read_text(encoding="utf-8"))
    docs = []
    for a in artefacte:
        # Textul pentru embedding combină câmpurile care descriu piesa
        text = (f"{a['denumire']}. Tip: {a['tip']}, {a.get('subtip', '')}. "
                f"Perioadă: {a['perioada']}. Proveniență: {a['provenienta']}. {a['descriere']}")
        docs.append({"id": a["id"], "text": text,
                     "metadata": {"sursa": "artefacte.json", "nume": a["denumire"], "sala": a["sala"]}})
    return docs


def _load_cladiri() -> list[dict]:
    """O clădire / un monument din cladiri.json = o unitate (ID-uri MON-001…)."""
    cladiri = json.loads((DATE_DIR / "cladiri.json").read_text(encoding="utf-8"))
    docs = []
    for c in cladiri:
        text = f"{c['denumire']}. {c['tip']}. {c['locatie']}. {c.get('descriere', '')}"
        docs.append({"id": c["id"], "text": text,
                     "metadata": {"sursa": "cladiri.json", "nume": c["denumire"], "sala": ""}})
    return docs


def _load_blocuri(fisier: str, prefix: str) -> list[dict]:
    """
    Taie un fișier text după antetele '=== INS-001 ===' sau '=== DOC-001 ==='.

    NU tăiem la linie goală: în inscriptii.txt și documente.txt există linii goale
    ÎN INTERIORUL fiecărei fișe (între text original, traducere și context).
    Tăierea la linie goală produce 31 de fragmente pentru 10 inscripții, multe fără
    ID și fără loc (C05, slide-ul 27). Antetul marchează granița reală.
    """
    continut = (DATE_DIR / fisier).read_text(encoding="utf-8")
    # Grupul de captură face ca re.split să păstreze ID-urile în listă:
    # [antetul fișierului, "INS-001", textul 1, "INS-002", textul 2, ...]
    parti = re.split(rf"^=== ({prefix}-\d{{3}}) ===.*$", continut, flags=re.MULTILINE)
    docs = []
    for i in range(1, len(parti), 2):           # sărim antetul fișierului (parti[0])
        id_, corp = parti[i], parti[i + 1].strip()
        tip = re.search(r"^Tip:\s*(.+)$", corp, re.MULTILINE)
        docs.append({"id": id_, "text": corp,
                     "metadata": {"sursa": fisier, "nume": tip.group(1) if tip else id_, "sala": ""}})
    return docs


def load_corpus() -> list[dict]:
    """Toate sursele: 25 artefacte + 8 clădiri + 10 inscripții + 8 documente = 51 de unități."""
    return (_load_artefacte() + _load_cladiri()
            + _load_blocuri("inscriptii.txt", "INS") + _load_blocuri("documente.txt", "DOC"))


# ─────────────────────────────────────────────────────────────────────────────
# 2–3. INDEXAREA — o singură dată, sau când se schimbă datele
# ─────────────────────────────────────────────────────────────────────────────

_embed_model: SentenceTransformer | None = None
_collection = None


def _get_model() -> SentenceTransformer:
    """Modelul de embeddings, încărcat o singură dată per proces (durează câteva secunde)."""
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def create_collection(force: bool = False):
    """
    Deschide colecția din .chromadb/ sau o (re)creează.

    Reindexăm dacă:
      - force=True (de exemplu după ce ați modificat datele);
      - colecția nu există sau e goală;
      - numărul de unități diferă de corpusul actual (index vechi, date schimbate).
    Colecția rămâne deschisă pentru search() — nu o mai deschidem a doua oară.
    """
    global _collection
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    corpus = load_corpus()

    # hnsw:space = cosine — fără el, ChromaDB folosește distanța L2,
    # iar 1 - distanța NU mai este o similaritate între 0 și 1.
    collection = client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    if not force and collection.count() == len(corpus):
        print(f"[RAG] Colecție existentă: {collection.count()} unități în .chromadb/ — fără reindexare.")
        _collection = collection
        return collection

    if force:
        print("[RAG] Reindexare cerută (force=True).")
    elif collection.count():
        print(f"[RAG] Reindexare: colecția avea {collection.count()} unități, corpusul are {len(corpus)}.")
    client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    print(f"[RAG] Indexare {len(corpus)} unități (artefacte, clădiri, inscripții, documente)...")
    # Același model trebuie folosit și la căutare — altfel vectorii nu sunt comparabili
    embeddings = _get_model().encode([d["text"] for d in corpus], batch_size=16)
    collection.add(
        ids=[d["id"] for d in corpus],
        documents=[d["text"] for d in corpus],
        metadatas=[d["metadata"] for d in corpus],
        embeddings=embeddings.tolist(),
    )
    print(f"[RAG] Indexare completă: {collection.count()} unități în .chromadb/")
    _collection = collection
    return collection


def _get_collection():
    """Colecția, deschisă o singură dată per proces."""
    global _collection
    if _collection is None:
        _collection = create_collection()
    return _collection


# ─────────────────────────────────────────────────────────────────────────────
# 4. CĂUTAREA ȘI FORMATAREA
# ─────────────────────────────────────────────────────────────────────────────

def search(query: str, n_results: int = 3, sursa: str | None = None) -> list[dict]:
    """
    Caută după sens în catalogul MINAC.

    Returns:
        Listă de {"id", "text", "metadata", "similarity"}, ordonată descrescător.
        ATENȚIE: întoarce MEREU n_results rezultate, chiar dacă niciunul nu e
        relevant — decizia de relevanță (pragul) e a harness-ului.
    """
    collection = _get_collection()
    q_embedding = _get_model().encode([query]).tolist()
    options = {"where": {"sursa": sursa}} if sursa else {}
    results = collection.query(
        query_embeddings=q_embedding,
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"],
        **options,
    )
    # Rezultatele vin ca liste de liste (câte una pentru fiecare întrebare trimisă);
    # am trimis o singură întrebare, deci luăm [0]
    return [{"id": id_, "text": doc, "metadata": meta, "similarity": round(1 - dist, 3)}
            for id_, doc, meta, dist in zip(results["ids"][0], results["documents"][0],
                                            results["metadatas"][0], results["distances"][0])]


def get_context(chunks: list[dict], max_chars: int = 1200) -> str:
    """
    Fragmentele ca bloc de text pentru prompt: fiecare începe cu [ID], ca să poată fi citat.
    Sala vine din metadate: nu e în textul indexat (nu ajută căutarea după sens),
    dar modelul are nevoie de ea ca să răspundă la „unde pot vedea…?”.
    """
    blocuri = []
    for c in chunks:
        sala = c["metadata"].get("sala")
        blocuri.append(f"[{c['id']}] {c['text'][:max_chars]}" + (f" Expus în: {sala}." if sala else ""))
    return "\n\n".join(blocuri)


def format_sources(chunks: list[dict]) -> str:
    """Lista de surse scrisă de cod, din metadate — nu din textul generat de model (C05, slide-ul 34)."""
    linii = []
    for c in chunks:
        meta = c["metadata"]
        sala = f" ({meta['sala']})" if meta.get("sala") else ""
        linii.append(f"  {c['id']} — {meta['nume']}{sala}")
    return "Surse:\n" + "\n".join(linii)


# ─── test rapid la rulare directă ────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")   # diacriticele în terminalul Windows

    print("=== Test modul RAG MINAC ===\n")
    create_collection(force=True)

    interogari = [
        "Ce instrumente medicale romane are muzeul?",
        "Ce privilegii a acordat Mircea cel Bătrân negustorilor din Chilia?",
        "Ce știi despre cetatea Histria?",
        "Ce mâncare se servește la cafeneaua muzeului?",
    ]
    for q in interogari:
        print(f"\n«{q}»")
        for r in search(q, n_results=3):
            marcaj = "✓" if r["similarity"] >= PRAG_RELEVANTA else "✗ sub prag"
            print(f"  [{r['similarity']}] {r['id']} — {r['metadata']['nume'][:55]}  {marcaj}")
