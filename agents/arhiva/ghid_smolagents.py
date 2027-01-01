# agents/ghid_smolagents.py
# Ghid MINAC cu smolagents: aceleași date și aceeași căutare după sens ca ghid_v5,
# dar bucla agentului și schema tool-urilor le scrie framework-ul.
# Laboratorul 6 — MVMOD.2.1.02 | Universitatea Ovidius Constanța
#
# Rulare (din folderul twin_muzeu/):
#   uv run agents/ghid_smolagents.py                          # cele 6 întrebări de test
#   uv run agents/ghid_smolagents.py "Ce știi despre Histria?"  # o întrebare
#   uv run agents/ghid_smolagents.py --pasi "Ce știi despre Histria?"  # + ce a făcut la fiecare pas

import json
import re
import sys
import time
import unicodedata
from pathlib import Path

from smolagents import DuckDuckGoSearchTool, LiteLLMModel, ToolCallingAgent, tool
from smolagents.utils import AgentGenerationError
from smolagents.memory import ActionStep
from smolagents.monitoring import LogLevel

sys.stdout.reconfigure(encoding="utf-8")   # diacriticele în terminalul Windows

# Rădăcina proiectului în sys.path: importăm config.py și pachetul memory/ (ca în ghid_v5)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import llm, LLM_PROVIDER          # config.py încarcă și .env (GROQ_API_KEY)
import memory.rag as rag                 # căutarea după sens din L05

# ─── configurare model ────────────────────────────────────────────────────────
FOLOSESTE_OLLAMA = "--ollama" in sys.argv or LLM_PROVIDER == "ollama"

if not FOLOSESTE_OLLAMA:
    # LiteLLM cunoaște prefixul "groq/"; cheia o citește din variabila de mediu GROQ_API_KEY
    model = LiteLLMModel(model_id="groq/openai/gpt-oss-120b", temperature=0.2)
    MAX_STEPS = 8
else:
    # Ollama local; "ollama_chat/" e prefixul recomandat de LiteLLM pentru tool calling
    model = LiteLLMModel(
        model_id="ollama_chat/llama3.2:3b",
        api_base="http://localhost:11434",
        temperature=0.2,
        num_ctx=8192,   # promptul smolagents are mii de tokeni; contextul implicit Ollama e prea mic
    )
    MAX_STEPS = 5       # un pas durează ~1 minut; modelul mic repetă apelurile, nu are rost să așteptăm 8


# ─── date MINAC ───────────────────────────────────────────────────────────────

def _load_json(filename: str) -> list[dict]:
    return json.loads((ROOT / "date" / filename).read_text(encoding="utf-8"))


ARTEFACTE = _load_json("artefacte.json")
CLADIRI = _load_json("cladiri.json")
TIPURI = sorted({a["tip"] for a in ARTEFACTE})   # bijuterie, bronz, ceramica, ...


def _fara_diacritice(text: str) -> str:
    """'romană' → 'romana': modelul nu scrie mereu diacriticele."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")

# ─── tools MINAC ──────────────────────────────────────────────────────────────

@tool
def search_knowledge_base(query: str) -> str:
    """
    Caută după sens în catalogul MINAC: artefacte, monumente, inscripții și documente.
    Folosește-l pentru întrebări despre colecție sau situri. Pentru inscripții după un nume,
    folosește search_inscriptions; pentru numărare exactă, folosește instrumentul de listare.
    Întoarce fragmentele relevante, fiecare cu ID-ul lui, sau un mesaj că nu există.

    Args:
        query: întrebarea completă a vizitatorului, în română, de ex. 'Ce obiecte de cosmetică are muzeul?'
    """
    rezultate = rag.search(query, n_results=4)
    # Garda din C05: retrieval-ul întoarce mereu rezultate; doar cele peste prag sunt relevante.
    relevante = [r for r in rezultate if r["similarity"] >= rag.PRAG_RELEVANTA]
    if not relevante:
        return f"Nu există în catalogul MINAC informații despre '{query}'."
    return rag.get_context(relevante, max_chars=400)


@tool
def get_artifact_details(artifact_id: str) -> str:
    """
    Întoarce fișa completă a unui artefact după ID. Folosește-l după search_knowledge_base,
    când vizitatorul vrea detalii despre o piesă anume.

    Args:
        artifact_id: ID-ul exact al artefactului, de forma 'ARH-001' … 'ARH-025'
    """
    a = next((x for x in ARTEFACTE if x["id"] == artifact_id.strip().upper()), None)
    if a is None:
        return f"Artefactul '{artifact_id}' nu există. ID-urile de artefacte sunt ARH-001 … ARH-025."
    campuri = ["denumire", "tip", "subtip", "cultura", "perioada", "provenienta",
               "material", "dimensiuni", "sala", "descriere"]
    return f"[{a['id']}]\n" + "\n".join(f"  {c}: {a[c]}" for c in campuri if a.get(c))


@tool
def list_by_type(artifact_type: str) -> str:
    """
    Listează TOATE artefactele unei categorii de material și le numără.
    Folosește-l pentru întrebări de tipul „ce/câte piese din ceramică are muzeul?”.

    Args:
        artifact_type: categoria de material, una dintre: bijuterie, bronz, ceramica, inscriptie, moneda, piatra, sticla
    """
    t = _fara_diacritice(artifact_type.lower().strip())
    t = {"monede": "moneda", "bijuterii": "bijuterie", "inscriptii": "inscriptie"}.get(t, t)
    found = [a for a in ARTEFACTE if a["tip"] == t]
    if not found:
        return f"Categoria '{artifact_type}' nu există. Categorii: {', '.join(TIPURI)}."
    linii = [f"  [{a['id']}] {a['denumire']} — {a['cultura']}, {a['provenienta']}" for a in found]
    return f"{len(found)} artefacte din categoria '{t}':\n" + "\n".join(linii)


@tool
def list_by_period(period: str) -> str:
    """
    Listează toate artefactele unei culturi sau perioade și le numără.
    Folosește-l pentru întrebări de tipul „câte piese romane/grecești are muzeul?”.

    Args:
        period: cultura sau secolul, cu sau fără diacritice, de ex. 'romană', 'greaca', 'sec. II'
    """
    q = _fara_diacritice(period.lower().strip())
    # 'cultura' conține „greacă”, „romană” ..., iar 'perioada' secolul („sec. II p.Chr.”)
    found = [a for a in ARTEFACTE
             if q in _fara_diacritice((a["cultura"] + " " + a["perioada"]).lower())]
    if not found:
        culturi = sorted({a["cultura"] for a in ARTEFACTE})
        return f"Nu există artefacte pentru '{period}'. Culturi din catalog: {', '.join(culturi)}."
    linii = [f"  [{a['id']}] {a['denumire']} — {a['provenienta']}" for a in found]
    return f"{len(found)} artefacte pentru '{period}':\n" + "\n".join(linii)


@tool
def get_building_info(building_name: str) -> str:
    """
    Întoarce fișa unui monument sau sit arheologic: tip, loc, perioadă, cultură, stare, descriere.
    Situri: Histria, Tropaeum Traiani (Adamclisi), Tomis, Callatis, Termele și Basilica din Histria,
    Edificiul cu Mozaic, Farul Genovez.

    Args:
        building_name: numele sitului sau o parte din el, de ex. 'Tropaeum', 'Callatis', 'Mozaic'
    """
    q = _fara_diacritice(building_name.lower().strip())
    c = next((x for x in CLADIRI if q in _fara_diacritice(x["denumire"].lower())), None)
    if c is None:
        return f"Nu am fișa '{building_name}'. Situri: {', '.join(x['denumire'] for x in CLADIRI)}."
    # Fără senzori_activi și date_simulate: nu țin de istoria sitului (le folosim în L11)
    campuri = ["tip", "locatie", "perioada_activitate", "cultura", "stare_conservare",
               "descriere", "zone_principale"]
    return f"[{c['id']}] {c['denumire']}\n" + "\n".join(f"  {k}: {c[k]}" for k in campuri if c.get(k))

@tool
def search_inscriptions(keyword: str) -> str:
    """Caută un cuvânt în inscripțiile catalogului MINAC și afișează fișele potrivite.
    Folosește acest instrument pentru întrebări despre inscripții care conțin un nume,
    de exemplu inscripții dedicate lui Zeus.

    Args:
        keyword: cuvânt sau nume de căutat, de exemplu 'Zeus'
    """
    q = _fara_diacritice(keyword.casefold().strip())
    if not q:
        return "Precizați un cuvânt de căutat."
    inscriptions = rag._load_blocuri("inscriptii.txt", "INS")
    results = [entry for entry in inscriptions if q in _fara_diacritice(entry["text"].casefold())]
    if not results:
        return f"Nu am găsit inscripții pentru '{keyword}'."
    return f"Inscripții găsite: {len(results)}\n\n" + "\n\n".join(
        f"[{entry['id']}] {entry['text']}" for entry in results
    )


# ─── instrucțiuni ─────────────────────────────────────────────────────────────
INSTRUCTIUNI = """Ești ghidul virtual al MINAC — Muzeul de Istorie Națională și Arheologie Constanța.
Catalogul are artefacte grecești și romane, monumente de la Histria, Tomis, Callatis și Adamclisi,
inscripții antice și documente medievale.

Reguli:
1. Cauți ÎNTOTDEAUNA întâi în catalog, cu tool-urile MINAC. Nu inventa artefacte, date sau cifre.
2. Folosești web_search DOAR pentru context istoric pe care catalogul nu îl are.
3. Dacă un tool spune că informația nu există, spui asta vizitatorului.
4. Citezi ID-ul când dai detalii (ex: ARH-013, MON-002).
5. Răspunzi în română.
6. Nu repeta un apel cu aceleași argumente: rezultatul ar fi același.
   Când ai informația necesară, răspunde imediat cu final_answer."""


# ─── creare agent ─────────────────────────────────────────────────────────────

def create_agent(fara_list_by_period: bool = False) -> ToolCallingAgent:
    """Agentul smolagents: tools MINAC + căutare web."""
    return ToolCallingAgent(
        tools=[
            search_knowledge_base,
            get_artifact_details,
            list_by_type,
            *([] if fara_list_by_period else [list_by_period]),
            search_inscriptions,
            get_building_info,
            *([] if FOLOSESTE_OLLAMA else [DuckDuckGoSearchTool(max_results=5)]),
        ],
        model=model,
        instructions=INSTRUCTIUNI,          # în versiunile vechi: system_prompt=
        max_steps=MAX_STEPS,
        verbosity_level=LogLevel.INFO,      # log pe fiecare pas; în versiunile vechi: verbose=True
    )

# ─── garda: răspunsul ajunge la vizitator doar dacă agentul a terminat ───────

MESAJ_FIX = "Nu am reușit să găsesc răspunsul în catalogul MINAC. Reformulați întrebarea."
INCERCARI_MODEL = 2                     # eroarea Groq „Tool choice is required” e intermitentă
ID_CATALOG = re.compile(r"\b[A-Z]{3}-\d{3}\b")   # ARH-013, MON-002, INS-001, DOC-007


def _observatii(agent: ToolCallingAgent) -> str:
    """Ce au întors tool-urile în pașii fără eroare (fără repetări)."""
    obs = []
    for pas in agent.memory.steps:
        if isinstance(pas, ActionStep) and pas.observations and not pas.error:
            text = pas.observations.strip()
            if text not in obs:
                obs.append(text)
    return "\n\n".join(obs)


def raspuns_din_observatii(question: str, agent: ToolCallingAgent, observatii: str | None = None) -> str | None:
    """
    Când agentul nu a terminat, informația poate fi deja în memory (modelul mic o găsește
    și apoi repetă apelurile). Cerem un răspuns DOAR din observații, cu un apel direct, și îl
    acceptăm numai dacă ID-urile citate apar în observații. Altfel: None → mesajul fix.
    """
    obs = observatii if observatii is not None else _observatii(agent)
    gasite = set(ID_CATALOG.findall(obs))
    if not gasite:                      # tool-urile n-au întors nicio fișă: nu avem din ce răspunde
        return None
    prompt = (f"Întrebarea vizitatorului: {question}\n\n"
              f"Rezultatele căutării în catalogul MINAC:\n{obs[:4000]}\n\n"
              "Răspunde în română, DOAR din aceste rezultate, și citează ID-urile (ex: ARH-013). "
              "Dacă rezultatele nu răspund la întrebare, spune asta.")
    try:
        if FOLOSESTE_OLLAMA:
            # Și rezerva folosește același furnizor local, nu configurația Groq.
            from openai import OpenAI
            local = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
            response = local.chat.completions.create(
                model="llama3.2:3b", temperature=0.2, max_tokens=512,
                messages=[{"role": "system", "content": "Ești ghidul virtual al MINAC. Nu inventezi nimic."},
                          {"role": "user", "content": prompt}],
            )
            raspuns = response.choices[0].message.content or ""
        else:
            raspuns = llm(prompt, system="Ești ghidul virtual al MINAC. Nu inventezi nimic.")
    except Exception as e:              # modelul indisponibil și la acest apel
        print(f"[ghid] Eroare la răspunsul din observații: {str(e)[:150]}")
        return None
    citate = set(ID_CATALOG.findall(raspuns or ""))
    # Garda verifică FORMA (ID-urile citate există în ce s-a găsit), nu și adevărul afirmațiilor.
    if not citate or not citate <= gasite:
        print(f"[ghid] Răspuns din observații respins: citează {sorted(citate - gasite) or 'niciun ID'}")
        return None
    return raspuns


def run_guide(question: str, agent: ToolCallingAgent | None = None) -> str:
    """Rulează ghidul pentru o întrebare; întoarce răspunsul sau un mesaj fix."""
    if agent is None:
        agent = create_agent()
    rez = None
    observatii_incercari = []
    for incercare in range(1, INCERCARI_MODEL + 1):
        try:
            rez = agent.run(question, return_full_result=True)
            break
        except AgentGenerationError as e:   # modelul n-a putut fi apelat sau a întors un răspuns respins
            # run() resetează memoria la următoarea încercare: salvăm observațiile utile acum.
            observatii = _observatii(agent)
            if observatii and observatii not in observatii_incercari:
                observatii_incercari.append(observatii)
            print(f"[ghid] Eroare de model (încercarea {incercare}): {str(e).splitlines()[-1][:150]}")
    if rez is not None and rez.state == "success":
        return str(rez.output)
    # max_steps_error (răspuns generat fără tools) sau eroare de model la fiecare încercare:
    # nu afișăm ce a generat modelul, dar folosim ce au găsit tool-urile, dacă au găsit ceva.
    observatii = _observatii(agent)
    if observatii and observatii not in observatii_incercari:
        observatii_incercari.append(observatii)
    raspuns = raspuns_din_observatii(question, agent, "\n\n".join(observatii_incercari))
    if raspuns:
        print("[ghid] Agentul nu a terminat; răspuns refăcut din observații (ID-uri verificate).")
        return raspuns
    return MESAJ_FIX                    # model de rezervă și retry pentru tools: vezi E06


# ─── ce a făcut agentul: pașii din memory ─────────────────────────────────────

def arata_pasii(agent: ToolCallingAgent) -> None:
    """Afișează, pentru fiecare pas: apelurile, observația (scurtată), eroarea, tokenii."""
    tok_in = tok_out = 0
    for pas in agent.memory.steps:
        if not isinstance(pas, ActionStep):      # TaskStep, PlanningStep: fără apeluri de tool
            continue
        apeluri = ", ".join(f"{tc.name}({json.dumps(tc.arguments, ensure_ascii=False)})"
                            for tc in (pas.tool_calls or []))
        print(f"  pas {pas.step_number}: {apeluri or '(fără apel)'}")
        if pas.observations:
            print(f"     obs: {pas.observations.strip().replace(chr(10), ' | ')[:150]}")
        if pas.error:
            print(f"     EROARE: {type(pas.error).__name__}: {str(pas.error)[:120]}")
        if pas.token_usage:
            tok_in += pas.token_usage.input_tokens
            tok_out += pas.token_usage.output_tokens
    print(f"  tokeni: {tok_in} intrare, {tok_out} ieșire")


# ─── main ─────────────────────────────────────────────────────────────────────

INTREBARI = [
    "Ce artefacte din ceramică există în colecție?",                 # list_by_type
    "Ce obiecte de cosmetică are muzeul?",                            # search_knowledge_base (după sens)
    "Câte piese romane are muzeul și din ce situri provin?",          # list_by_period
    "Ce știi despre Tropaeum Traiani de la Adamclisi?",               # get_building_info
    "Care era importanța Tomisului în comerțul greco-roman la Marea Neagră?",  # web_search
    "Ce amfore grecești din Histria are muzeul?",                     # test de refuz: nu există
]

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--ollama"]
    cu_pasi = "--pasi" in args
    fara_list_by_period = "--fara-list-by-period" in args
    args = [a for a in args if a != "--fara-list-by-period"]
    args = [a for a in args if a != "--pasi"]
    intrebari = [" ".join(args)] if args else INTREBARI

    agent = create_agent(fara_list_by_period=fara_list_by_period)
    if cu_pasi:
        agent.logger.level = LogLevel.OFF   # nu dublăm log-ul: afișăm noi pașii la final

    for q in intrebari:
        print(f"\n{'=' * 65}\nVIZITATOR: {q}\n{'=' * 65}")
        t0 = time.time()
        raspuns = run_guide(q, agent)
        print(f"\nGHID ({time.time() - t0:.0f} s): {raspuns}\n")
        if cu_pasi:
            arata_pasii(agent)
