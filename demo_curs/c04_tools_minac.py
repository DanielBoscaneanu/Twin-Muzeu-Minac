# demo_curs/c04_tools_minac.py
# Tool-urile MINAC (aceleași ca în ghid_v3, Laborator 03) și schemele lor JSON
# pentru function calling nativ (ghid_v4, Laborator 04).
# Fișier autonom: nu depinde de agents/ghid_v1..v3, ca să poată fi rulat
# înainte ca să fi scris laboratoarele.
# Curs 04 — MVMOD.2.1.02 | Universitatea Ovidius Constanța

import json
from pathlib import Path

DATE = Path(__file__).resolve().parent.parent / "date"
ARTIFACTS = json.loads((DATE / "artefacte.json").read_text(encoding="utf-8"))
BUILDINGS = json.loads((DATE / "cladiri.json").read_text(encoding="utf-8"))

# Tipurile care există efectiv în catalog (câmpul 'tip' din artefacte.json)
TIPURI_CATALOG = sorted({a["tip"] for a in ARTIFACTS})


# ─────────────────────────────────────────────────────────────────────────────
# TOOL-URILE (funcții Python obișnuite, string → string)
# ─────────────────────────────────────────────────────────────────────────────

def search_artifacts(query: str) -> str:
    """Caută termenul în câmpurile text ale artefactelor; afișează max. 5."""
    q = query.lower().strip()
    campuri = ["denumire", "descriere", "cultura", "provenienta",
               "tip", "subtip", "sala", "perioada", "material"]
    gasite = [a for a in ARTIFACTS
              if any(q in str(a.get(c, "")).lower() for c in campuri)]
    if not gasite:
        return f"Nu am găsit artefacte pentru termenul '{query}'."
    linii = [f"[{a['id']}] {a['denumire']} | {a['tip']} | {a['cultura']} | "
             f"{a['perioada']} | {a['sala']}" for a in gasite[:5]]
    return (f"Găsite {len(gasite)} artefacte pentru '{query}' "
            f"(afișez primele {min(5, len(gasite))}):\n" + "\n".join(linii))


def get_artifact_details(artifact_id: str) -> str:
    """Fișa completă a unui artefact, după ID (ex. 'ARH-011')."""
    cod = artifact_id.strip().upper()
    a = next((x for x in ARTIFACTS if x["id"] == cod), None)
    if a is None:
        exemple = ", ".join(x["id"] for x in ARTIFACTS[:10])
        return f"Artefactul cu ID '{cod}' nu există în catalog. Exemple de ID-uri valide: {exemple}"
    return (f"[{a['id']}] {a['denumire']}\n"
            f"  Tip: {a['tip']} / {a.get('subtip', '—')} | Perioadă: {a['perioada']} | "
            f"Cultură: {a['cultura']}\n"
            f"  Material: {a['material']} | Proveniență: {a['provenienta']} | Sala: {a['sala']}")


ALIASURI_TIP = {
    "ceramică": "ceramica", "monedă": "moneda", "monede": "moneda",
    "piatră": "piatra", "inscripție": "inscriptie", "inscripții": "inscriptie",
    "sticlă": "sticla", "bijuterii": "bijuterie",
}

def list_by_type(artifact_type: str) -> str:
    """Toate artefactele unui tip din catalog (normalizează aliasurile)."""
    t = artifact_type.lower().strip()
    t = ALIASURI_TIP.get(t, t)
    gasite = [a for a in ARTIFACTS if a["tip"] == t]
    if not gasite:
        return (f"Nu am găsit artefacte de tip '{artifact_type}'. "
                f"Tipuri disponibile: {', '.join(TIPURI_CATALOG)}")
    linii = [f"  [{a['id']}] {a['denumire']} | {a['perioada']}" for a in gasite]
    return f"Artefacte de tip '{t}' ({len(gasite)} piese):\n" + "\n".join(linii)


def get_building_info(building_name: str) -> str:
    """Monumentele din cladiri.json care conțin termenul căutat."""
    q = building_name.lower().strip()
    gasite = [b for b in BUILDINGS
              if any(q in str(b.get(c, "")).lower()
                     for c in ["denumire", "locatie", "tip", "descriere"])]
    if not gasite:
        nume = ", ".join(b["denumire"] for b in BUILDINGS)
        return f"Nu am găsit monumente pentru '{building_name}'. Monumente disponibile: {nume}"
    linii = [f"{b['denumire']} | {b['tip']} | {b.get('perioada_activitate', '—')}"
             for b in gasite]
    return f"Monumente/situri găsite ({len(gasite)}):\n" + "\n".join(linii)


TOOL_FUNCTIONS = {
    "search_artifacts":     search_artifacts,
    "get_artifact_details": get_artifact_details,
    "list_by_type":         list_by_type,
    "get_building_info":    get_building_info,
}


# ─────────────────────────────────────────────────────────────────────────────
# SCHEMELE JSON (ce vede modelul)
# ─────────────────────────────────────────────────────────────────────────────

def _tool(nume, descriere, param, descriere_param, enum=None):
    """Construiește schema unui tool cu un singur parametru string obligatoriu."""
    proprietate = {"type": "string", "description": descriere_param}
    if enum:
        proprietate["enum"] = enum
    return {"type": "function", "function": {
        "name": nume, "description": descriere,
        "parameters": {"type": "object",
                       "properties": {param: proprietate},
                       "required": [param]}}}


def tools_schema(varianta: str) -> list[dict]:
    """
    varianta = "l04"        → schema din prima versiune a Laboratorului 04
                              (enum scris de mână: conține 'statueta', care nu e
                              tip în catalog, și îi lipsesc 'piatra', 'sticla')
    varianta = "date"       → enum-ul vine din catalog (TIPURI_CATALOG),
                              descrierile rămân cele vechi
    varianta = "descrieri"  → enum din catalog + descrieri care spun CÂND
                              se folosește fiecare tool și ce NU face
                              (aceasta e schema din L04 după corectură)
    """
    if varianta == "l04":
        enum_tip = ["ceramica", "moneda", "bronz", "inscriptie", "statueta", "bijuterie"]
    else:
        enum_tip = TIPURI_CATALOG

    if varianta == "descrieri":
        d_search = ("Caută un termen în denumirea, descrierea, cultura, perioada și "
                    "proveniența artefactelor. Folosiți-l pentru FORME sau obiecte "
                    "(statuetă, amforă, opaiț, oglindă), culturi și locuri. "
                    "Afișează cel mult 5 rezultate, cu numărul total găsit.")
        d_list = ("Listează TOATE artefactele unei categorii de material din catalog. "
                  "Categoriile sunt materiale, nu forme: o statuetă poate fi 'piatra' "
                  "sau 'ceramica'. Pentru forme folosiți search_artifacts.")
    else:
        d_search = ("Caută artefacte în catalogul MINAC după un termen de căutare. "
                    "Folosiți pentru întrebări generale despre tipuri de artefacte, "
                    "culturi, perioade sau locuri de proveniență.")
        d_list = ("Listează toate artefactele de un anumit tip. "
                  "Folosiți pentru a obține o listă completă a unui tip specific.")

    return [
        _tool("search_artifacts", d_search, "query",
              "Termenul de căutare, ex. 'amforă', 'romană', 'Tomis'."),
        _tool("get_artifact_details",
              "Returnează detalii complete despre un artefact după ID-ul său exact. "
              "Folosiți după ce ați găsit un ID. ID-urile au forma 'ARH-001'.",
              "artifact_id", "ID-ul exact al artefactului, ex: 'ARH-001'."),
        _tool("list_by_type", d_list, "artifact_type",
              "Tipul de artefact.", enum_tip),
        _tool("get_building_info",
              "Returnează informații despre monumente și situri arhitecturale "
              "(Histria, Tomis, Adamclisi, Capidava etc.).",
              "building_name", "Numele monumentului, ex: 'Histria'."),
    ]


def a_gasit_date(rezultat: str) -> bool:
    """True dacă rezultatul unui tool conține date, nu un mesaj de tip 'nu am găsit'."""
    return not rezultat.startswith(("Nu am găsit", "Artefactul cu ID", "Eroare", "Argument invalid"))
