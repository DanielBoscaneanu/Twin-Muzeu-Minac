# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "chromadb==1.5.9",
#     "sentence-transformers==6.2.0",
#     "transformers==5.22.2",
#     "torch==2.15.0",
#     "openai==3.49.0",
# ]
# ///
# Versiuni fixate (noiembrie 2026): cu ele s-au obținut cifrele din prezentarea C05.
# La o actualizare, rulați din nou demo-ul și comparați cifrele cu cele de pe slide-uri.
# demo_curs/c05_rag_minac.py
# Experimentele din prezentarea Curs 05 — RAG și memoria agentului, pe catalogul MINAC.
#
# Rulare (din folderul twin_muzeu/):
#   uv run demo_curs/c05_rag_minac.py embeddings   # similaritatea cosinus între fraze
#   uv run demo_curs/c05_rag_minac.py cuvinte      # căutare după cuvinte vs. după sens
#   uv run demo_curs/c05_rag_minac.py chunking     # cum tăiem inscriptii.txt și documente.txt
#   uv run demo_curs/c05_rag_minac.py retrieval    # index ChromaDB + top-3 pentru câteva întrebări
#   uv run demo_curs/c05_rag_minac.py rag          # generare cu llama3.2:3b (Ollama): fără / cu context
#   uv run demo_curs/c05_rag_minac.py episodic     # jurnal JSONL între sesiuni + întrebarea de continuare
#   uv run demo_curs/c05_rag_minac.py toate
#
# Prima rulare descarcă modelul de embeddings (~470 MB); uv run instalează pachetele din antet.
# Cu python simplu: pip install chromadb==1.5.9 sentence-transformers==6.2.0 transformers==5.22.2 torch==2.15.0 openai==3.49.0
# Index-ul se ține în memorie (chromadb.Client): demo-ul nu lasă fișiere în urmă,
# cu excepția jurnalului episodic din demo_curs/c05_jurnal_demo.jsonl.
# Curs 05 — MVMOD.2.1.02 | Universitatea Ovidius Constanța

import json
import os
import re
import sys
import warnings

# Dacă TensorFlow e instalat în același Python, transformers îl încarcă și afișează
# mesaje oneDNN / protobuf. Demo-ul folosește doar PyTorch, deci îl dezactivăm.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore", message="Protobuf gencode version")
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")   # diacriticele în terminalul Windows

ROOT = Path(__file__).resolve().parent.parent
DATE = ROOT / "date"
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

_model = None


def model():
    """Modelul de embeddings, încărcat o singură dată."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def cos(a, b) -> float:
    import numpy as np
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ─── încărcarea corpusului: o unitate = un artefact / o inscripție / un document ───

def incarca_artefacte() -> list[dict]:
    docs = []
    for a in json.loads((DATE / "artefacte.json").read_text(encoding="utf-8")):
        text = (f"{a['denumire']}. Tip: {a['tip']}, {a.get('subtip', '')}. "
                f"Perioadă: {a['perioada']}. Proveniență: {a['provenienta']}. {a['descriere']}")
        docs.append({"id": a["id"], "text": text,
                     "meta": {"sursa": "artefacte.json", "nume": a["denumire"], "sala": a["sala"]}})
    return docs


def incarca_cladiri() -> list[dict]:
    docs = []
    for c in json.loads((DATE / "cladiri.json").read_text(encoding="utf-8")):
        text = f"{c['denumire']}. {c['tip']}. {c['locatie']}. {c.get('descriere', '')}"
        docs.append({"id": c["id"], "text": text,
                     "meta": {"sursa": "cladiri.json", "nume": c["denumire"], "sala": ""}})
    return docs


def incarca_blocuri(fisier: str, prefix: str) -> list[dict]:
    """Taie fișierul după antetele '=== INS-001 ===' / '=== DOC-001 ==='."""
    text = (DATE / fisier).read_text(encoding="utf-8")
    parti = re.split(rf"^=== ({prefix}-\d{{3}}) ===.*$", text, flags=re.MULTILINE)
    docs = []
    for i in range(1, len(parti), 2):
        id_, corp = parti[i], parti[i + 1].strip()
        tip = re.search(r"^Tip:\s*(.+)$", corp, re.MULTILINE)
        docs.append({"id": id_, "text": corp,
                     "meta": {"sursa": fisier, "nume": tip.group(1) if tip else id_, "sala": ""}})
    return docs


def corpus() -> list[dict]:
    return (incarca_artefacte() + incarca_cladiri()
            + incarca_blocuri("inscriptii.txt", "INS") + incarca_blocuri("documente.txt", "DOC"))


def construieste_index(docs: list[dict]):
    try:
        import chromadb
    except ImportError:
        print("\nLipsește pachetul chromadb. Rulați cu `uv run demo_curs/c05_rag_minac.py ...` "
              "(instalează singur dependențele din antet) sau `pip install chromadb`.")
        sys.exit(1)
    client = chromadb.Client()   # în memorie; în laborator: PersistentClient(".chromadb")
    col = client.get_or_create_collection("minac_c05", metadata={"hnsw:space": "cosine"})
    vect = model().encode([d["text"] for d in docs], batch_size=16).tolist()
    col.add(ids=[d["id"] for d in docs], documents=[d["text"] for d in docs],
            metadatas=[d["meta"] for d in docs], embeddings=vect)
    return col


def cauta(col, intrebare: str, k: int = 3) -> list[dict]:
    q = model().encode([intrebare]).tolist()
    r = col.query(query_embeddings=q, n_results=k, include=["documents", "metadatas", "distances"])
    return [{"id": i, "text": t, "meta": m, "sim": round(1 - d, 3)}
            for i, t, m, d in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])]


# ─── experimente ──────────────────────────────────────────────────────────────

def exp_embeddings():
    print("\n=== 1. Embeddings: similaritate cosinus ===")
    fraze = [
        ("Afară e cald azi.", "Temperatura este ridicată."),
        ("Denar roman de argint.", "Monedă romană din tezaurul de la Casicea."),
        ("Afară e cald azi.", "Monedă romană din tezaurul de la Casicea."),
        ("Vas pentru vin.", "Oinophoros."),
    ]
    v0 = model().encode([fraze[0][0]])
    print(f"Dimensiunea unui vector: {v0.shape[1]}")
    print(f"Primele 5 valori pentru «{fraze[0][0]}»: {[round(float(x), 3) for x in v0[0][:5]]}")
    for a, b in fraze:
        va, vb = model().encode([a, b])
        print(f"  sim = {cos(va, vb):.3f}   «{a}» vs «{b}»")


def cauta_cuvinte(intrebare: str) -> list[str]:
    """Căutare după cuvinte (ca search_catalog din ghid_v1, dar pe fiecare cuvânt ≥ 4 litere)."""
    cuvinte = [c for c in re.findall(r"\w+", intrebare.lower()) if len(c) >= 4]
    gasite = []
    for a in json.loads((DATE / "artefacte.json").read_text(encoding="utf-8")):
        text = " ".join(str(a.get(c, "")) for c in
                        ("denumire", "descriere", "tip", "subtip", "material", "provenienta")).lower()
        if any(c in text for c in cuvinte):
            gasite.append(a["id"])
    return gasite


def exp_cuvinte():
    print("\n=== 2. Căutare după cuvinte vs. după sens (doar artefacte.json) ===")
    col = construieste_index(incarca_artefacte())
    for q in ["recipient pentru vin", "instrumente medicale", "jucării pentru copii",
              "obiecte de cosmetică", "arme din epoca bronzului"]:
        kw = cauta_cuvinte(q)
        sem = cauta(col, q, k=3)
        print(f"\n«{q}»")
        print(f"  cuvinte: {len(kw)} rezultate {kw[:6]}{' …' if len(kw) > 6 else ''}")
        print("  sens:    " + " | ".join(f"{r['id']} {r['meta']['nume'][:38]} ({r['sim']})" for r in sem))


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    cuvinte = text.split()
    bucati, start = [], 0
    while start < len(cuvinte):
        bucati.append(" ".join(cuvinte[start:start + chunk_size]))
        start += chunk_size - overlap
    return bucati


def exp_chunking():
    print("\n=== 3. Chunking ===")
    text = (DATE / "inscriptii.txt").read_text(encoding="utf-8")
    naiv = [b.strip() for b in text.split("\n\n") if b.strip()]
    print(f"inscriptii.txt tăiat la linie goală (L05, varianta inițială): {len(naiv)} fragmente")
    for b in naiv[1:6]:
        print("   ·", b.replace("\n", " ⏎ ")[:90])
    bun = incarca_blocuri("inscriptii.txt", "INS")
    print(f"inscriptii.txt tăiat după antet '=== INS-NNN ===': {len(bun)} fragmente")
    print(f"   lungime (cuvinte): min {min(len(d['text'].split()) for d in bun)}, "
          f"max {max(len(d['text'].split()) for d in bun)}")
    docs = incarca_blocuri("documente.txt", "DOC")
    lung = [len(d["text"].split()) for d in docs]
    print(f"documente.txt: {len(docs)} documente, lungimi în cuvinte: {lung}")
    for size, ov in [(500, 50), (100, 20), (50, 10)]:
        n = sum(len(chunk_text(d["text"], size, ov)) for d in docs)
        print(f"   chunk_text(size={size}, overlap={ov}) → {n} bucăți")

    # aceeași întrebare, două granularități
    col_mari = construieste_index(docs)
    mici = [{"id": f"{d['id']}#{j}", "text": b, "meta": d["meta"]}
            for d in docs for j, b in enumerate(chunk_text(d["text"], 50, 10))]
    import chromadb  # noqa: F401  (index separat, alt nume de colecție)
    client = __import__("chromadb").Client()
    col_mici = client.get_or_create_collection("minac_mici", metadata={"hnsw:space": "cosine"})
    col_mici.add(ids=[m["id"] for m in mici], documents=[m["text"] for m in mici],
                 metadatas=[m["meta"] for m in mici],
                 embeddings=model().encode([m["text"] for m in mici]).tolist())
    q = "Ce privilegii a acordat Mircea cel Bătrân negustorilor din Chilia?"
    print(f"\n«{q}»")
    print("  documente întregi: " + " | ".join(f"{r['id']} ({r['sim']})" for r in cauta(col_mari, q)))
    print("  bucăți de 50 cuv.: " + " | ".join(f"{r['id']} ({r['sim']})" for r in cauta(col_mici, q)))


INTREBARI = [
    "Ce instrumente medicale romane are muzeul?",
    "Ce privilegii a acordat Mircea cel Bătrân negustorilor din Chilia?",
    "Ce știi despre cetatea Histria?",
    "Ce mâncare se servește la cafeneaua muzeului?",
]


def exp_retrieval():
    print("\n=== 4. Retrieval pe tot corpusul ===")
    docs = corpus()
    from collections import Counter
    print(f"Index: {len(docs)} unități — {dict(Counter(d['meta']['sursa'] for d in docs))}")
    col = construieste_index(docs)
    for q in INTREBARI:
        print(f"\n«{q}»")
        for r in cauta(col, q):
            print(f"  [{r['sim']}] {r['id']} — {r['meta']['nume'][:60]}")


SYSTEM = ("Ești ghidul virtual al MINAC (Muzeul de Istorie Națională și Arheologie Constanța). "
          "Răspunzi în română, EXCLUSIV pe baza contextului furnizat. După fiecare fapt "
          "citezi sursa: [ID]. Dacă informația nu apare în context, spui: "
          "„Nu dețin informații despre acest subiect în catalogul MINAC.”")


def exp_rag(prag: float = 0.40):
    print("\n=== 5. Generare cu llama3.2:3b (Ollama), temperatura 0.1 ===")
    from openai import OpenAI
    llm = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
    col = construieste_index(corpus())

    def intreaba(mesaje):
        r = llm.chat.completions.create(model="llama3.2:3b", messages=mesaje,
                                        temperature=0.1, max_tokens=300)
        return r.choices[0].message.content.strip()

    for q in INTREBARI[:2] + INTREBARI[3:]:
        print(f"\n{'═' * 70}\n«{q}»")
        print("--- fără context:")
        print(intreaba([{"role": "user", "content": q}]))
        rez = cauta(col, q)
        relevante = [r for r in rez if r["sim"] >= prag]
        print(f"--- retrieval: {[(r['id'], r['sim']) for r in rez]} → peste prag {prag}: "
              f"{[r['id'] for r in relevante]}")
        context = "\n\n".join(f"[{r['id']}] {r['text'][:1200]}" for r in relevante) or "(niciun fragment relevant)"
        print("--- cu context (promptul cere „Nu dețin informații…” când contextul nu ajută):")
        print(intreaba([{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": f"Context:\n{context}\n\nÎntrebare: {q}"}]))
        if not relevante:
            # garda din cod: fără fragmente peste prag, modelul nu mai este apelat deloc
            print("--- cu gardă în harness: «Nu dețin informații despre acest subiect "
                  "în catalogul MINAC.» (mesaj fix, fără apel LLM)")


class EpisodicMemory:
    """Aceeași clasă ca pe slide-ul 37 și în memory/episodic.py (Laboratorul 05)."""

    def __init__(self, path):
        self.path = Path(path)

    def save(self, action, result, context=""):
        entry = {"timestamp": datetime.now().isoformat(timespec="seconds"),
                 "action": action, "result": result, "context": context}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def load_recent(self, n=10):
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(l) for l in lines[-n:] if l.strip()]


def exp_episodic():
    print("\n=== 6. Memorie episodică: jurnal JSONL + întrebarea de continuare ===")
    jurnal = Path(__file__).resolve().parent / "c05_jurnal_demo.jsonl"
    jurnal.unlink(missing_ok=True)          # pornim de la un jurnal gol, ca rezultatul să fie reproductibil
    col = construieste_index(corpus())

    # Sesiunea 1: o întrebare, retrieval real, salvăm ce s-a găsit (fără apel la LLM)
    q1 = "Ce instrumente medicale romane are muzeul?"
    gasite = cauta(col, q1)
    EpisodicMemory(jurnal).save(action="search_knowledge_base",
                                result=", ".join(r["id"] for r in gasite), context=q1)
    print(f"Sesiunea 1: «{q1}» → {[(r['id'], r['sim']) for r in gasite]}")
    print(f"  scris în {jurnal.name}: {jurnal.read_text(encoding='utf-8').strip()}")

    # Sesiunea 2: o instanță nouă citește fișierul, ca după repornirea programului
    episoade = EpisodicMemory(jurnal).load_recent(5)
    print(f"\nSesiunea 2 citește {len(episoade)} episod(e): "
          + "; ".join(f"{e['context']} → {e['result']}" for e in episoade))
    q2 = "Unde le pot vedea?"
    variante = [("căutată singură", q2),
                ("căutată împreună cu întrebarea anterioară", f"{episoade[-1]['context']} {q2}")]
    for eticheta, interogare in variante:
        print(f"\n«{q2}» — {eticheta}:")
        for r in cauta(col, interogare):
            sala = r["meta"]["sala"] or "—"
            print(f"  [{r['sim']}] {r['id']} — {r['meta']['nume'][:50]}  | sala: {sala}")


if __name__ == "__main__":
    ce = sys.argv[1] if len(sys.argv) > 1 else "toate"
    pasi = {"embeddings": exp_embeddings, "cuvinte": exp_cuvinte, "chunking": exp_chunking,
            "retrieval": exp_retrieval, "rag": exp_rag, "episodic": exp_episodic}
    for nume, f in pasi.items():
        if ce in (nume, "toate"):
            f()
