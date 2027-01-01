# demo_curs/c04_fc_experiment.py
# Experimentele din prezentarea Curs 04 — function calling nativ pe catalogul MINAC.
# Bucla este cea din ghid_v4 (Laborator 04); opțional i se adaugă un strat de
# validare a argumentelor și o gardă pentru răspunsurile fără date.
#
# Rulare (din folderul twin_muzeu/):
#   uv run demo_curs/c04_fc_experiment.py                      # schema inițială L04, fără validare
#   uv run demo_curs/c04_fc_experiment.py --schema date        # enum-ul luat din catalog
#   uv run demo_curs/c04_fc_experiment.py --schema date --validare
#   uv run demo_curs/c04_fc_experiment.py --schema descrieri --validare
#   uv run demo_curs/c04_fc_experiment.py --ollama --repetari 4   # model local, de 4 ori
#   uv run demo_curs/c04_fc_experiment.py --intrebare "Câte inscripții are muzeul?"
#
# Fără --ollama se folosesc clientul și modelul din config.py (Laborator 01).
# Rezultatele variază de la o rulare la alta: de aceea există --repetari.
# Curs 04 — MVMOD.2.1.02 | Universitatea Ovidius Constanța

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c04_tools_minac import TOOL_FUNCTIONS, tools_schema, a_gasit_date

sys.stdout.reconfigure(encoding="utf-8")   # diacriticele în terminalul Windows

SYSTEM_PROMPT = (
    "Ești ghidul digital al Muzeului de Istorie Națională și Arheologie "
    "Constanța (MINAC). Răspunzi în română. "
    "Folosești instrumentele disponibile pentru a căuta informații precise "
    "din catalogul muzeului înainte de a formula un răspuns. "
    "Nu inventa informații — bazează-te întotdeauna pe datele din catalog."
)

RASPUNS_FARA_DATE = ("Nu am găsit în catalogul MINAC date care să răspundă la întrebare. "
                     "Încercați o formulare diferită (de exemplu, un material sau un loc).")

INTREBARI_IMPLICITE = [
    "Câte monede are muzeul și ce știi despre cetatea Histria?",   # două tool-uri, în paralel
    "Listează toate statuetele din colecție și clasifică-le pe epoci.",  # capcana enum-ului
]


# ─────────────────────────────────────────────────────────────────────────────
# STRATUL DE VALIDARE — rulează ÎNAINTE de execuția tool-ului
# ─────────────────────────────────────────────────────────────────────────────

def valideaza_apel(nume: str, argumente_text: str, schema: list[dict]) -> tuple[dict | None, str]:
    """
    Verifică un tool call față de schema declarată.
    Întoarce (argumente, "") dacă apelul e valid, altfel (None, mesaj de eroare).
    Mesajul de eroare ajunge la model ca rezultat al tool-ului, ca să se poată corecta.
    """
    definitie = next((t["function"] for t in schema if t["function"]["name"] == nume), None)
    if definitie is None:
        return None, f"Eroare: instrumentul '{nume}' nu este definit."

    try:
        argumente = json.loads(argumente_text or "{}")
    except json.JSONDecodeError:
        return None, f"Argument invalid: argumentele nu sunt JSON valid: {argumente_text!r}"
    if not isinstance(argumente, dict):
        return None, "Argument invalid: se aștepta un obiect JSON."

    parametri = definitie["parameters"]
    for obligatoriu in parametri.get("required", []):
        if obligatoriu not in argumente:
            return None, f"Argument invalid: lipsește parametrul obligatoriu '{obligatoriu}'."
    for cheie, valoare in argumente.items():
        specificatie = parametri["properties"].get(cheie)
        if specificatie is None:
            return None, f"Argument invalid: parametrul '{cheie}' nu există."
        if specificatie["type"] == "string" and not isinstance(valoare, str):
            return None, f"Argument invalid: '{cheie}' trebuie să fie text."
        if "enum" in specificatie and valoare not in specificatie["enum"]:
            return None, (f"Argument invalid: {cheie}='{valoare}' nu este permis. "
                          f"Valori permise: {', '.join(specificatie['enum'])}.")
    return argumente, ""


# ─────────────────────────────────────────────────────────────────────────────
# BUCLA (harness-ul) — ca run_fc_agent din ghid_v4
# ─────────────────────────────────────────────────────────────────────────────

def ruleaza(client, model, intrebare, schema, validare, max_steps=6, afiseaza=True):
    """Rulează agentul; întoarce traseul ca listă de pași (pentru statistici)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": intrebare}]
    traseu = []
    date_gasite = False      # garda: a întors vreun tool date reale?
    garda_folosita = False

    for pas in range(1, max_steps + 1):
        raspuns = client.chat.completions.create(
            model=model, messages=messages, tools=schema,
            tool_choice="auto", temperature=0.1, max_tokens=1024)
        choice = raspuns.choices[0]
        apeluri = choice.message.tool_calls or []

        if not apeluri:                                   # răspuns final
            text = choice.message.content or ""
            # Garda (ca în Laborator 03): un răspuns final fără date din catalog
            # e respins o dată; modelul primește o instrucțiune explicită.
            if validare and not date_gasite and not garda_folosita:
                garda_folosita = True
                if afiseaza:
                    print(f"  Pas {pas} — [gardă] răspuns final fără date din catalog, respins")
                traseu.append({"pas": pas, "garda": True, "raspuns_respins": text})
                messages.append({"role": "assistant", "content": text})
                messages.append({"role": "user", "content": (
                    "Niciun instrument nu a întors date din catalog. Încearcă alt "
                    "instrument sau alt termen; dacă nici așa nu găsești, spune "
                    "explicit că nu ai găsit, fără să dai exemple inventate.")})
                continue
            # A doua oară fără date: ultimul cuvânt îl are codul, nu modelul.
            if validare and not date_gasite:
                if afiseaza:
                    print(f"  Pas {pas} — [gardă] din nou fără date; răspunsul modelului e înlocuit:\n"
                          f"    (respins) {text[:120]!r}")
                text = RASPUNS_FARA_DATE
                traseu.append({"pas": pas, "raspuns": text, "inlocuit": True})
                if afiseaza:
                    print(f"    {text}")
                return traseu
            if afiseaza:
                print(f"  Pas {pas} — răspuns final ({choice.finish_reason}):\n    "
                      + text.replace("\n", "\n    "))
            traseu.append({"pas": pas, "raspuns": text})
            return traseu

        messages.append(choice.message)   # mesajul assistant cu tool_calls, ÎNAINTE de rezultate
        pas_curent = {"pas": pas, "apeluri": []}
        for tc in apeluri:
            if validare:
                argumente, eroare = valideaza_apel(tc.function.name, tc.function.arguments, schema)
            else:
                try:
                    argumente, eroare = json.loads(tc.function.arguments or "{}"), ""
                except json.JSONDecodeError:
                    argumente, eroare = {}, "Eroare: argumente JSON invalide."
            if eroare:
                rezultat = eroare
            elif tc.function.name in TOOL_FUNCTIONS:
                try:
                    rezultat = TOOL_FUNCTIONS[tc.function.name](**argumente)
                except TypeError as e:        # parametru lipsă sau în plus
                    rezultat = f"Eroare: {e}"
            else:
                rezultat = f"Eroare: instrumentul '{tc.function.name}' nu este definit."

            date_gasite = date_gasite or a_gasit_date(rezultat)
            if afiseaza:
                print(f"  Pas {pas} — {tc.function.name}({tc.function.arguments})")
                print("           → " + rezultat.splitlines()[0][:110])
            pas_curent["apeluri"].append({"tool": tc.function.name,
                                          "argumente": tc.function.arguments,
                                          "rezultat": rezultat})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": rezultat})
        traseu.append(pas_curent)

    traseu.append({"pas": "limita"})
    return traseu


def creeaza_client(ollama: bool):
    """Clientul din config.py sau, cu --ollama, un client local fără cheie API."""
    if ollama:
        from openai import OpenAI
        return OpenAI(api_key="ollama", base_url="http://localhost:11434/v1"), "llama3.2:3b"
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from config import client, MODEL_TEXT
    return client, MODEL_TEXT


def main():
    p = argparse.ArgumentParser(description="Experimente function calling — Curs 04")
    p.add_argument("--schema", choices=["l04", "date", "descrieri"], default="l04")
    p.add_argument("--validare", action="store_true",
                   help="validează argumentele față de schemă + gardă pentru răspunsuri fără date")
    p.add_argument("--repetari", type=int, default=1)
    p.add_argument("--ollama", action="store_true", help="folosește llama3.2:3b local")
    p.add_argument("--intrebare", action="append", help="poate fi dată de mai multe ori")
    p.add_argument("--jsonl", help="salvează traseele într-un fișier .jsonl")
    a = p.parse_args()

    client, model = creeaza_client(a.ollama)
    schema = tools_schema(a.schema)
    intrebari = a.intrebare or INTREBARI_IMPLICITE
    fisier = open(a.jsonl, "w", encoding="utf-8") if a.jsonl else None

    print(f"Model: {model} | schema: {a.schema} | validare: {'da' if a.validare else 'nu'}")
    for intrebare in intrebari:
        statistici = Counter()
        for k in range(a.repetari):
            print(f"\n{'═' * 70}\n{intrebare}  (rularea {k + 1}/{a.repetari})\n{'═' * 70}")
            t0 = time.perf_counter()
            traseu = ruleaza(client, model, intrebare, schema, a.validare)
            durata = time.perf_counter() - t0
            # Statistici simple pentru slide-uri
            pasi_cu_apeluri = [p for p in traseu if "apeluri" in p]
            if any(len(p["apeluri"]) > 1 for p in pasi_cu_apeluri):
                statistici["pas cu mai multe apeluri (paralel)"] += 1
            if any("nu este permis" in c["rezultat"] for p in pasi_cu_apeluri for c in p["apeluri"]):
                statistici["argument respins de validare"] += 1
            if any(p.get("garda") for p in traseu):
                statistici["gardă activată"] += 1
            if any(p.get("inlocuit") for p in traseu):
                statistici["răspuns înlocuit de cod"] += 1
            if any(c["tool"] == "search_artifacts" and a_gasit_date(c["rezultat"])
                   for p in pasi_cu_apeluri for c in p["apeluri"]):
                statistici["search_artifacts a găsit date"] += 1
            print(f"  [{durata:.1f} s]")
            if fisier:
                fisier.write(json.dumps({"intrebare": intrebare, "rulare": k + 1,
                                         "schema": a.schema, "validare": a.validare,
                                         "model": model, "traseu": traseu},
                                        ensure_ascii=False) + "\n")
        if statistici:
            print(f"\nStatistici pentru „{intrebare}” ({a.repetari} rulări):")
            for eticheta, n in statistici.items():
                print(f"  {eticheta}: {n}/{a.repetari}")
    if fisier:
        fisier.close()


if __name__ == "__main__":
    main()
