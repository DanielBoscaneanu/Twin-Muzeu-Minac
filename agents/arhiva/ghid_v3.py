# agents/ghid_v3.py
# Ghid v3 — Buclă ReAct manuală cu tools MINAC
# Laboratorul 3 — MVMOD.2.1.02 | Universitatea Ovidius Constanța

import json
import re
import sys
import unicodedata
from collections.abc import Callable
from pathlib import Path

# Adăugăm folderul agents/ în sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Reutilizăm datele și funcțiile din laboratoarele anterioare
from ghid_v1 import search_catalog, ARTIFACTS, BUILDINGS, _format_artifact
from ghid_v2 import classify_artifact

# Importăm clientul configurat și funcțiile din config
from config import client, MODEL_TEXT

print("[ghid_v3] Module încărcate. Agentul ReAct MINAC pornit.")


# ─────────────────────────────────────────────────────────────────────────────
# DEFINIRE TOOLS (funcții Python obișnuite)
# ─────────────────────────────────────────────────────────────────────────────
# Un tool este o funcție Python care primește un string și returnează un string.
# LLM-ul nu execută codul — Python îl execută după ce parsează instrucțiunea LLM.

def search_artifacts(query: str) -> str:
    """
    Tool: caută artefacte în catalogul MINAC după un termen.
    Returnează un text formatat cu artefactele găsite (maxim 5).
    Dacă nu găsește nimic, returnează un mesaj clar.
    """
    results = search_catalog(query)
    if not results:
        return f"Nu am găsit artefacte pentru termenul '{query}'."

    # Returnăm maxim 5 rezultate pentru a nu supraîncărca contextul LLM
    lines = []
    for a in results[:5]:
        epoch = classify_artifact(a)
        lines.append(
            f"[{a['id']}] {a['denumire']}\n"
            f"  Tip: {a['tip']} | Cultură: {a['cultura']} | Epocă: {epoch}\n"
            f"  Proveniență: {a['provenienta']} | Sala: {a['sala']}"
        )

    header = f"Găsite {len(results)} artefacte pentru '{query}' (afișez primele {min(5, len(results))}):"
    return header + "\n\n" + "\n\n".join(lines)


def get_artifact_details(artifact_id: str) -> str:
    """
    Tool: returnează descrierea completă a unui artefact după ID-ul său.
    ID-urile au forma 'ARH-001', 'ARH-011' etc.
    Returnează eroare dacă ID-ul nu există.
    """
    # Normalizăm ID-ul (eliminăm spații, convertim la uppercase)
    artifact_id = artifact_id.strip().upper()

    # Căutăm artefactul în catalog
    artifact = next((a for a in ARTIFACTS if a["id"] == artifact_id), None)

    if artifact is None:
        available_ids = [a["id"] for a in ARTIFACTS[:10]]
        return (
            f"Artefactul cu ID '{artifact_id}' nu există în catalog.\n"
            f"Exemple de ID-uri valide: {', '.join(available_ids)}..."
        )

    # Returnăm detalii complete + clasificare epocă
    epoch = classify_artifact(artifact)
    return (
        f"{_format_artifact(artifact)}\n"
        f"  Clasificare epocă: {epoch}"
    )


def list_by_type(artifact_type: str) -> str:
    """
    Tool: listează toate artefactele de un anumit tip.
    Tipuri valide (câmpul 'tip' din artefacte.json):
    'ceramica', 'moneda', 'bronz', 'piatra', 'inscriptie', 'sticla', 'bijuterie'.
    Returnează numărul total și lista artefactelor.
    """
    # Normalizăm tipul la lowercase fără diacritice pentru comparație robustă
    artifact_type_lower = artifact_type.lower().strip()

    # Mapăm variante cu diacritice la forma din JSON
    type_aliases = {
        "ceramică": "ceramica",
        "ceramica": "ceramica",
        "monedă": "moneda",
        "monede": "moneda",
        "moneda": "moneda",
        "bronz": "bronz",
        "piatră": "piatra",
        "piatra": "piatra",
        "inscripție": "inscriptie",
        "inscripții": "inscriptie",
        "inscriptie": "inscriptie",
        "sticlă": "sticla",
        "sticla": "sticla",
        "bijuterie": "bijuterie",
        "bijuterii": "bijuterie",
    }

    normalized_type = type_aliases.get(artifact_type_lower, artifact_type_lower)

    results = [a for a in ARTIFACTS if a.get("tip", "").lower() == normalized_type]

    if not results:
        all_types = sorted(set(a.get("tip", "") for a in ARTIFACTS))
        return (
            f"Nu am găsit artefacte de tip '{artifact_type}'.\n"
            f"Tipuri disponibile: {', '.join(all_types)}"
        )

    lines = [f"  [{a['id']}] {a['denumire']} | {a['cultura']} | {a['provenienta']}" for a in results]
    return (
        f"Artefacte de tip '{normalized_type}' ({len(results)} piese):\n"
        + "\n".join(lines)
    )


def get_building_info(building_name: str) -> str:
    """
    Tool: returnează informații despre un monument/sit arhitectural din cladiri.json.
    Caută case-insensitive în câmpurile: denumire, locatie, perioada_activitate, tip, descriere.
    """
    query = building_name.lower().strip()

    # Câmpurile de căutare în cladiri.json.
    # DE CE „perioada_activitate”: așa se numește câmpul în cladiri.json
    # (în artefacte.json se numește „perioada”). Cu numele greșit, .get()
    # nu dă eroare — întoarce în tăcere valoarea implicită „—”.
    search_fields = ["denumire", "locatie", "perioada_activitate", "tip", "descriere"]

    results = []
    for building in BUILDINGS:
        for field in search_fields:
            if query in str(building.get(field, "")).lower():
                results.append(building)
                break

    if not results:
        # Afișăm ce monumente există
        names = [b.get("denumire", "—") for b in BUILDINGS]
        return (
            f"Nu am găsit monumente pentru '{building_name}'.\n"
            f"Monumente disponibile: {', '.join(names)}"
        )

    # Formatăm rezultatele
    lines = []
    for b in results:
        lines.append(
            f"{b.get('denumire', '—')}\n"
            f"  Tip: {b.get('tip', '—')} | Locație: {b.get('locatie', '—')}\n"
            f"  Perioadă: {b.get('perioada_activitate', '—')}\n"
            f"  Descriere: {b.get('descriere', '—')}"
        )

    return f"Monumente/situri găsite ({len(results)}):\n\n" + "\n\n".join(lines)


def count_by_culture(culture_name: str) -> str:
    """Numără artefactele după cultură și afișează până la cinci exemple."""
    def normalize(value: str) -> str:
        # Normalizarea elimină diferențele de majuscule și diacritice.
        decomposed = unicodedata.normalize("NFKD", value.casefold().strip())
        return "".join(char for char in decomposed if not unicodedata.combining(char))

    query = normalize(culture_name)
    if not query:
        return "Nu am găsit artefacte: precizați o cultură."

    # DE CE subșir: „roman” poate include romană imperială și romano-creștină;
    # „romană” este mai restrictiv și nu include automat forma „romano”.
    results = [a for a in ARTIFACTS if query in normalize(str(a.get("cultura", "")))]
    if not results:
        return f"Nu am găsit artefacte pentru cultura '{culture_name}'."

    examples = [f"  [{a['id']}] {a['denumire']}" for a in results[:5]]
    return (f"Cultura '{culture_name}': {len(results)} artefacte. "
            f"Exemple (primele {len(examples)}):\n" + "\n".join(examples))


# Registrul tools-urilor: mapăm numele (string) la funcția Python.
# Valorile sunt funcțiile însele (fără paranteze), apelate mai târziu cu TOOLS[nume](arg).
# Callable[[str], str] = funcție care primește un string și returnează un string.
# Dicționarul este și lista albă (whitelist): modelul poate „atinge” doar funcțiile de aici.
TOOLS: dict[str, Callable[[str], str]] = {
    "search_artifacts": search_artifacts,
    "get_artifact_details": get_artifact_details,
    "list_by_type": list_by_type,
    "count_by_culture": count_by_culture,
    "get_building_info": get_building_info,
}


# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT PENTRU AGENTUL REACT
# ─────────────────────────────────────────────────────────────────────────────

REACT_SYSTEM_PROMPT = """Ești un agent ReAct specializat în colecția Muzeului MINAC Constanța.
La fiecare pas răspunzi cu UN SINGUR bloc JSON valid, fără alt text.

Dacă ai nevoie de un instrument:
{"thought": "ce raționez acum", "action": "numele_tool", "action_input": "inputul pentru tool"}

Când observațiile primite conțin datele necesare pentru răspuns:
{"thought": "ce date din observații folosesc în răspuns", "action": null, "answer": "răspunsul complet în română"}

Instrumente disponibile:
- search_artifacts(query) — caută un text exact în catalog; folosește cuvinte-cheie scurte (ex: "amfor", "denar")
- get_artifact_details(artifact_id) — detalii complete pentru un ID (ex: "ARH-001")
- list_by_type(artifact_type) — listează artefacte după tip (ceramica/moneda/bronz/piatra/inscriptie/sticla/bijuterie)
- count_by_culture(culture_name) — numără artefactele după cultură și oferă exemple (ex: "greacă", "roman", "Coslogeni")
- get_building_info(building_name) — informații despre monumente (Histria, Adamclisi, Tomis etc.)

Dacă un instrument nu găsește nimic, încearcă alt termen sau alt instrument înainte să răspunzi.

Reguli:
- Răspunde NUMAI cu JSON valid, fără text înainte sau după acolade.
- Un singur obiect JSON și o singură acțiune pe pas.
- Folosește instrumente pentru orice informație despre colecție — nu inventa date.
- Răspunsul final conține DOAR informații din observațiile primite. Nu adăuga artefacte,
  monumente, date sau interpretări care nu apar acolo; dacă ceva lipsește, spune că nu ai
  găsit informația în catalog.
- Când action este null, câmpul "answer" conține răspunsul final complet în română.
- Maxim 5 pași înainte de răspunsul final.
"""
# DE CE exemplul de „thought” pentru răspunsul final cere datele folosite, nu
# „am tot ce îmi trebuie”: la testare, modelul a copiat formula din exemplu
# chiar din primul pas, fără să fi folosit vreun instrument.


# ─────────────────────────────────────────────────────────────────────────────
# BUCLA REACT
# ─────────────────────────────────────────────────────────────────────────────

# DE CE: un model poate întoarce un răspuns gol de mai multe ori la rând (vezi
# secțiunea „Probleme reale întâlnite la testare”). Reîncercăm de câteva ori,
# dar nu la nesfârșit: după MAX_ATTEMPTS oprim agentul controlat.
MAX_ATTEMPTS = 3   # încercări pentru UN pas, dacă modelul întoarce un răspuns gol

# ── COMUTATOR: afișarea raționamentului intern ──────────────────────────────
# Modelele de raționament (pe Groq: openai/gpt-oss-120b) produc, înainte de
# răspunsul vizibil, un raționament intern. Groq îl întoarce separat, în câmpul
# „reasoning” al mesajului; nu face parte din răspunsul pe care îl parsăm.
#   True  → după fiecare apel LLM afișăm începutul acestui raționament,
#           pe un rând care începe cu „[raționament intern: …]”.
#   False → nu îl afișăm; terminalul arată doar Thought / Action / Observation.
# DE CE implicit True: în laborator vrem să vedeți ce face un model de
# raționament „în spate” și să comparați raționamentul intern cu câmpul
# „thought” din JSON. Pentru rulări curate, schimbați în False.
# Cu un model fără raționament intern (ex. llama3.2:3b prin Ollama) câmpul
# lipsește, deci nu se afișează nimic, indiferent de valoarea comutatorului.
SHOW_REASONING = True
REASONING_PREVIEW = 300   # câte caractere din raționament afișăm (restul e trunchiat cu „…”)

# DE CE: modelul își poate scrie răspunsul JSON în raționamentul intern în loc
# de răspunsul vizibil. Căutăm ultimul obiect care începe cu {"thought" ...
JSON_START = re.compile(r'\{\s*"thought"')


def extract_json_from_reasoning(reasoning: str) -> str:
    """
    Caută în raționamentul intern ultimul obiect JSON care începe cu {"thought"
    și îl întoarce ca text. Întoarce "" dacă nu găsește unul valid.

    DE CE: la testarea pe Groq, gpt-oss-120b a întors uneori un răspuns vizibil
    gol, iar JSON-ul corect apărea la finalul raționamentului intern, de exemplu:
        '... Let's do search_artifacts.{"thought": "...", "action": "list_by_type", ...'
    Răspunsul există, dar în canalul greșit. Îl recuperăm de acolo.

    DE CE e acceptabil: ce recuperăm trece prin ACELEAȘI verificări ca orice
    răspuns al modelului (json.loads, tool-ul trebuie să existe în TOOLS, garda
    pentru date din catalog). Nu acordăm încredere în plus raționamentului.
    """
    matches = list(JSON_START.finditer(reasoning))
    if not matches:
        return ""
    try:
        # raw_decode citește un singur obiect JSON și ignoră textul de după el
        obj, _ = json.JSONDecoder().raw_decode(reasoning[matches[-1].start():])
    except json.JSONDecodeError:
        return ""   # JSON tăiat sau incomplet: nu ghicim, reîncercăm apelul
    return json.dumps(obj, ensure_ascii=False)


def call_llm(messages: list[dict]) -> str:
    """
    Un apel LLM care cere un răspuns JSON. Întoarce mereu un text NEGOL
    sau ridică o excepție (pe care bucla ReAct o tratează controlat).

    Ordinea de rezervă, fiecare cu justificarea ei:
      1. JSON mode (response_format) — constrânge sintaxa, conform API-ului.
      2. Dacă JSON mode dă eroare (Groq: 400 „json_validate_failed”),
         continuăm FĂRĂ JSON mode. Formatul e cerut oricum în system prompt,
         iar json.loads din bucla ReAct îl verifică.
      3. Dacă răspunsul vizibil e gol, încercăm să recuperăm JSON-ul din
         raționamentul intern (extract_json_from_reasoning).
      4. Dacă nici acolo nu e nimic utilizabil, reîncercăm apelul, fără să
         consumăm un pas al buclei și fără să adăugăm un mesaj gol în istoric.
    """
    params = dict(
        model=MODEL_TEXT,
        messages=messages,
        temperature=0.1,
        # DE CE 2048: gpt-oss-120b e un model de raționament; raționamentul
        # intern consumă și el din acest buget. Cu 512, răspunsul rămânea gol.
        max_tokens=2048,
    )
    json_mode = True
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if json_mode:
            try:
                response = client.chat.completions.create(
                    **params, response_format={"type": "json_object"}
                )
            except Exception as e:
                # DE CE: eroarea JSON mode apare intermitent și, odată apărută la
                # un pas, tinde să se repete — renunțăm la JSON mode pentru restul
                # încercărilor acestui pas, ca să nu pierdem apeluri.
                print(f"  [încercarea {attempt}: JSON mode a eșuat ({str(e)[:60]}…) — continui fără JSON mode]")
                json_mode = False
                response = client.chat.completions.create(**params)
        else:
            response = client.chat.completions.create(**params)

        choice = response.choices[0]
        content = (choice.message.content or "").strip()

        # Câmpul „reasoning” există doar la modelele de raționament (pe Groq: gpt-oss);
        # la alte modele lipsește — de aceea folosim getattr, care nu aruncă excepții.
        reasoning = getattr(choice.message, "reasoning", None) or ""
        if SHOW_REASONING and reasoning:
            # Afișăm pe un singur rând (înlocuim trecerile la rând cu spații)
            fragment = reasoning[:REASONING_PREVIEW].replace("\n", " ")
            trunchiat = "…" if len(reasoning) > REASONING_PREVIEW else ""
            print(f"  [raționament intern: {fragment}{trunchiat}]")

        if content:
            return content

        # Răspuns vizibil gol: încercăm să recuperăm JSON-ul din raționament
        recovered = extract_json_from_reasoning(reasoning)
        if recovered:
            # DE CE afișăm: cine rulează trebuie să vadă că răspunsul nu a venit
            # pe calea normală — transparența ajută la depanare și la evaluare.
            print(f"  [încercarea {attempt}: răspuns gol, dar JSON-ul a fost găsit în raționament — îl folosesc]")
            return recovered

        # DE CE afișăm finish_reason și tokenii: „length” ar însemna buget prea mic;
        # „stop” înseamnă că modelul a crezut că a terminat (altă cauză).
        usage = getattr(response, "usage", None)
        tokens = getattr(usage, "completion_tokens", "?")
        print(f"  [încercarea {attempt}: răspuns gol — finish_reason={choice.finish_reason}, "
              f"tokeni generați={tokens}, raționament intern={len(reasoning)} caractere]")

    raise RuntimeError(f"modelul a întors un răspuns gol de {MAX_ATTEMPTS} ori la rând")


def tool_found_data(observation: str) -> bool:
    """
    True dacă tool-ul a întors date, nu un mesaj de eșec („Nu am găsit…”,
    „Artefactul cu ID … nu există”, „Instrumentul … nu există”).

    DE CE: garda din bucla ReAct trebuie să știe dacă agentul a obținut efectiv
    date din catalog. La testare, modelul a căutat un monument inexistent,
    a primit „Nu am găsit…” și a răspuns apoi cu descrieri inventate. Un apel
    de tool fără rezultat nu trebuie să deblocheze răspunsul final.

    Simplificare de laborator: recunoaștem eșecul după textul returnat.
    Dacă tools-urile ar întoarce rezultate structurate (ex. un dict cu
    câmpul "found"), verificarea ar fi mai sigură.
    """
    return not observation.startswith(("Nu am găsit", "Artefactul cu ID", "Instrumentul"))


def run_react_agent(question: str, max_steps: int = 5, verbose: bool = True) -> str:
    """
    Implementarea manuală a buclei ReAct pentru ghidul MINAC.

    Pași:
    1. Trimitem întrebarea + system prompt la LLM.
    2. LLM returnează JSON cu thought + action sau thought + answer.
    3. Dacă action nu este null: executăm tool-ul în Python, adăugăm observația.
    4. Repetăm de la pasul 2 cu contextul extins.
    5. Când action este null: returnăm câmpul answer.

    Principiul (C03): LLM-ul PROPUNE, codul VERIFICĂ și EXECUTĂ.
    De aceea trei situații primesc o observație de corectare, în loc de
    oprire sau de acceptare:
      - răspunsul nu este JSON valid;
      - modelul cere un tool care nu există;
      - modelul dă răspunsul final înainte ca vreun tool să fi întors date
        din catalog (o căutare fără rezultat nu contează).

    max_steps = numărul maxim de iterații (pentru siguranță, evităm bucle infinite).
    verbose = True afișează fiecare pas în terminal.
    """
    # Istoricul conversației — se extinde la fiecare iterație.
    # DE CE: API-ul nu ține minte nimic între apeluri; noi retrimitem tot istoricul.
    messages = [
        {"role": "system", "content": REACT_SYSTEM_PROMPT},
        {"role": "user",   "content": question},
    ]
    tools_with_data = 0   # câte apeluri de tool au întors date din catalog

    if verbose:
        print(f"\n{'═' * 60}")
        print(f"ÎNTREBARE: {question}")
        print('═' * 60)

    for step in range(1, max_steps + 1):
        # Antetul pasului îl afișăm ÎNAINTE de apelul LLM, ca rândurile scrise de
        # call_llm (raționament intern, diagnostic) să apară sub pasul căruia îi aparțin.
        if verbose:
            print(f"\nPas {step}:")

        # ── Apel LLM ─────────────────────────────────────────────────────────
        try:
            raw_content = call_llm(messages)
        except Exception as e:
            # DE CE: o eroare de rețea, o limită de rată sau răspunsuri goale
            # repetate nu trebuie să oprească programul cu traceback — agentul
            # se oprește controlat și raportează motivul.
            if verbose:
                print(f"  EROARE API — {e}")
            return f"Eroare la apelul LLM: {e}"

        # ── Parsare JSON ──────────────────────────────────────────────────────
        try:
            parsed = json.loads(raw_content)
            # DE CE: un JSON valid poate fi și o listă sau un număr; noi avem
            # nevoie de un obiect cu câmpurile thought / action / answer.
            if not isinstance(parsed, dict):
                raise ValueError("JSON-ul nu este un obiect {...}")
        except (json.JSONDecodeError, ValueError) as e:
            # DE CE nu oprim agentul: o greșeală de format e recuperabilă —
            # îi spunem modelului ce a greșit și îi dăm încă o șansă (consumă un pas).
            observation = (
                f"Răspunsul tău nu a fost un obiect JSON valid ({e}). "
                "Răspunde DOAR cu un singur obiect JSON, în formatul cerut."
            )
        else:
            thought = parsed.get("thought", "")
            # DE CE .get(): un JSON valid poate avea câmpuri lipsă; .get nu aruncă excepții
            action  = parsed.get("action")   # None → răspuns final

            if verbose:
                print(f"  Thought:     {thought}")

            # ── Răspuns final ─────────────────────────────────────────────────
            if action is None:
                if tools_with_data > 0:
                    final_answer = parsed.get("answer", "Niciun răspuns furnizat.")
                    if verbose:
                        print(f"  → Răspuns final:\n{final_answer}")
                    return final_answer
                # Garda: un răspuns despre colecție fără date obținute din catalog
                # nu este acceptat. DE CE: la testare, modelul a răspuns din primul
                # pas, fără niciun tool, că muzeul are „12 inscripții” (catalogul are 2).
                # System prompt-ul îi interzicea să inventeze — promptul nu e o garanție.
                observation = (
                    "Nu ai obținut încă date din catalog: fie nu ai folosit niciun "
                    "instrument, fie căutările nu au găsit nimic. Folosește un instrument "
                    "(eventual cu alt termen sau alt tool) înainte de răspunsul final."
                )
            else:
                # ── Execuție tool ─────────────────────────────────────────────
                # Simplificare de laborator: orice argument e convertit la str.
                # Un agent robust ar valida tipul și valorile permise ale argumentului.
                action_input = str(parsed.get("action_input", ""))

                if verbose:
                    print(f"  Action:      {action}({repr(action_input)})")

                # DE CE dicționarul TOOLS: e lista albă — modelul poate „atinge”
                # doar funcțiile de aici, nimic altceva din program.
                if action in TOOLS:
                    observation = TOOLS[action](action_input)
                    if tool_found_data(observation):
                        tools_with_data += 1
                else:
                    # DE CE observație, nu excepție: modelul primește lista corectă
                    # și se poate corecta la pasul următor.
                    observation = (
                        f"Instrumentul '{action}' nu există. "
                        f"Instrumente valide: {', '.join(TOOLS.keys())}"
                    )

        if verbose:
            # Afișăm primele 200 de caractere din observație (poate fi lungă)
            obs_preview = observation[:200] + ("..." if len(observation) > 200 else "")
            print(f"  Observation: {obs_preview}")

        # ── Actualizare context ───────────────────────────────────────────────
        # Adăugăm răspunsul LLM-ului curent în istoricul conversației
        messages.append({"role": "assistant", "content": raw_content})
        # Adăugăm observația (rezultatul tool-ului sau mesajul de corectare).
        # DE CE o scrie codul: observația vine din execuția reală a tool-ului,
        # nu din textul modelului — modelul nu poate „inventa” un rezultat.
        # DE CE anunțăm ultimul pas: modelul nu numără pașii. La testare, agentul
        # avea deja datele, dar a mai cerut un tool la pasul 5 și s-a oprit la
        # limită fără răspuns. Înaintea ultimului pas îi cerem explicit răspunsul.
        if step == max_steps - 1:
            next_instruction = (
                "Următorul pas este ULTIMUL: formulează acum răspunsul final "
                '("action": null), folosind doar datele din observațiile de până aici.'
            )
        else:
            next_instruction = "Continuă cu pasul următor sau formulează răspunsul final."
        messages.append({
            "role": "user",
            "content": f"Observation: {observation}\n{next_instruction}",
        })

    # DE CE max_steps: fără limită, un model care nu ajunge la răspuns ar
    # cicla la nesfârșit — și fiecare pas costă un apel API.
    limit_message = f"Limita de {max_steps} pași atinsă fără răspuns final."
    if verbose:
        print(f"\n  → {limit_message}")
    return limit_message


# ─────────────────────────────────────────────────────────────────────────────
# TESTARE
# ─────────────────────────────────────────────────────────────────────────────


# EVALUARE, RAFINARE ȘI REFLECȚIE
SCORE_THRESHOLD = 7
TEST_QUESTIONS = [
    "Ce știți despre ceramica romană din colecție?",
    "Există vreun artefact legat de împăratul Traian?",
]

EVALUATOR_PROMPT = """Ești evaluatorul unui ghid al muzeului MINAC.
Evaluezi răspunsul după completitudine, acuratețe, citarea ID-urilor și claritate.
Nu ai acces la catalog: nu pretinde că ai verificat faptele din catalog.
Repere: 9–10 complet și precis, cu ID-uri; 6–7 util, dar incomplet;
1–3 vag, speculativ sau fără legătură cu întrebarea.
Răspunde numai cu JSON: {"scor": <întreg 1-10>, "motiv": "<explicație>"}."""

REFINER_PROMPT = """Ești redactorul ghidului muzeului MINAC.
Îmbunătățești claritatea răspunsului pe baza feedbackului, folosind doar
informațiile din răspunsul inițial. Nu ai acces la catalog: nu adăuga ID-uri,
artefacte, săli sau perioade noi. Dacă lipsesc date, spune că nu sunt disponibile.
Răspunde în română, concis."""

ID_PATTERN = re.compile(r"ARH-\d{3}")


def evaluate_answer(question: str, answer: str) -> dict:
    """Cere un scor JSON; la eroare returnează scorul de rezervă 5."""
    try:
        response = client.chat.completions.create(
            model=MODEL_TEXT,
            messages=[
                {"role": "system", "content": EVALUATOR_PROMPT},
                {"role": "user", "content": f"Întrebare: {question}\n\nRăspuns: {answer}"},
            ],
            temperature=0.0,
            max_tokens=2048,
            response_format={"type": "json_object"},
        )
        data = json.loads(response.choices[0].message.content or "")
        score = data["scor"]
        if type(score) is not int or not 1 <= score <= 10:
            raise ValueError("scorul trebuie să fie un întreg între 1 și 10")
        return {"scor": score, "motiv": str(data.get("motiv", ""))}
    except Exception as exc:
        return {"scor": 5, "motiv": f"Evaluare invalidă: {exc}"}


def refine_answer(question: str, answer: str, evaluation: dict) -> str:
    """Cere o singură reformulare, fără date noi."""
    response = client.chat.completions.create(
        model=MODEL_TEXT,
        messages=[
            {"role": "system", "content": REFINER_PROMPT},
            {"role": "user", "content": (
                f"Întrebare: {question}\n\nRăspuns inițial: {answer}\n\n"
                f"Scor: {evaluation['scor']}/10. Feedback: {evaluation['motiv']}\n"
                "Scrie răspunsul îmbunătățit."
            )},
        ],
        temperature=0.3,
        max_tokens=2048,
    )
    return (response.choices[0].message.content or "").strip()


def find_invented_ids(initial: str, refined: str) -> list[str]:
    """Detectează ID-uri adăugate sau inexistente în catalog."""
    initial_ids = set(ID_PATTERN.findall(initial))
    refined_ids = set(ID_PATTERN.findall(refined))
    valid_ids = {artifact["id"] for artifact in ARTIFACTS}
    return sorted((refined_ids - initial_ids) | (refined_ids - valid_ids))


def _run_evaluation(question: str, verbose: bool = True) -> str:
    """Rulează ReAct, evaluarea și, dacă este necesar, rafinarea."""
    initial = run_react_agent(question, verbose=verbose)
    if initial.startswith(("Eroare la apelul LLM:", "Limita de ")):
        print("[Evaluare] Agentul nu a produs un răspuns; nu îl evaluez.")
        return initial

    evaluation = evaluate_answer(question, initial)
    print(f"\n[Evaluator] scor {evaluation['scor']}/10 — {evaluation['motiv']}")
    if evaluation["scor"] >= SCORE_THRESHOLD:
        print("[Decizie] Scor suficient; păstrez răspunsul inițial.")
        return initial

    print("[Refiner] Scor sub 7; încerc o singură îmbunătățire.")
    try:
        refined = refine_answer(question, initial, evaluation)
    except Exception as exc:
        print(f"[Refiner] Eroare: {exc}. Păstrez răspunsul inițial.")
        return initial
    if not refined:
        print("[Refiner] Răspuns gol; păstrez răspunsul inițial.")
        return initial
    invented = find_invented_ids(initial, refined)
    if invented:
        print(f"[Gardă] ID-uri neverificate: {invented}. Păstrez răspunsul inițial.")
        return initial
    return refined


def reflect_on_uncertainty(question: str, answer: str) -> str:
    """Caută o singură dată când răspunsul conține expresii de incertitudine."""
    uncertainty = ("probabil", "posibil", "nu știu", "nu stiu", "nu sunt sigur", "nu sunt sigură", "nu sunt sigura")
    if not any(phrase in answer.casefold() for phrase in uncertainty):
        return answer

    # Căutarea este textuală: alegem un cuvânt semnificativ din întrebare.
    excluded = {"exista", "există", "vreun", "artefact", "artefacte", "despre", "colecție", "colectie", "muzeul", "știți", "stiti", "care", "este", "pentru", "acest", "aceasta", "cultura"}
    words = re.findall(r"[^\W\d_]+", question.casefold())
    candidates = [word for word in words if len(word) >= 4 and word not in excluded]
    if not candidates:
        print("[Reflecție] Nu am găsit un termen potrivit pentru căutare.")
        return answer
    query = candidates[-1]
    print(f"[Reflecție] Răspuns incert; caut o singură dată: {query}.")
    observation = search_artifacts(query)
    if not tool_found_data(observation):
        print("[Reflecție] Căutarea nu a găsit date; păstrez răspunsul.")
        return answer
    return (answer + "\n\n[Reflecție] Date suplimentare din catalog "
            "(verificați relevanța lor):\n" + observation)


def run_with_eval(question: str, verbose: bool = True) -> str:
    """Evaluează răspunsul și verifică o singură dată eventualele incertitudini."""
    answer = _run_evaluation(question, verbose)
    if answer.startswith(("Eroare la apelul LLM:", "Limita de ")):
        return answer
    return reflect_on_uncertainty(question, answer)


if __name__ == "__main__":
    if "--eval" in sys.argv:
        for question in TEST_QUESTIONS:
            final = run_with_eval(question)
            print(f"\nRĂSPUNS FINAL:\n{final}\n" + "─" * 60)
        sys.exit(0)
    print("\n" + "=" * 60)
    print("  Ghid Digital MINAC — Versiunea 3 (Agent ReAct)")
    print("  Muzeul de Istorie Națională și Arheologie Constanța")
    print("=" * 60)

    # Întrebări care necesită 2-3 pași de raționament
    test_questions = [
        # Un pas: căutare directă
        "Ce amfore există în colecția MINAC și în ce sală se află?",
        # Doi-trei pași: caută → (reformulează) → detalii
        "Găsește o monedă romană și spune-mi mai multe despre ea.",
        # Doi pași: tip + monument
        "Câte inscripții are muzeul și ce știi despre Histria?",
        # Trei pași: multi-criteriu
        "Caută artefacte din bronz, alege unul și descrie-i epoca istorică.",
        # Test get_building_info
        "Ce monumente arhitecturale sunt legate de cultura romană la Constanța?",
    ]

    for q in test_questions:
        # Cu verbose=True, run_react_agent afișează singur răspunsul final
        # (sau motivul opririi) — nu îl mai tipărim încă o dată aici.
        run_react_agent(q, max_steps=5, verbose=True)
        print("\n" + "─" * 60 + "\n")
