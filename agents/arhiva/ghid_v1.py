"""Ghid digital MINAC - Laboratorul 1.

Agent Q&A simplu peste catalogul local al Muzeului de Istorie Nationala
si Arheologie Constanta.
"""

import json
import sys
from pathlib import Path

# La rularea `uv run agents/ghid_v1.py`, Python adauga numai agents/ in
# sys.path. Adaugam explicit radacina proiectului pentru config.py.
BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import llm


DATA_DIR = BASE_DIR / "date"


def _load_json(filename: str) -> list[dict]:
    """Citeste un fisier JSON UTF-8 din directorul date/."""
    with (DATA_DIR / filename).open(encoding="utf-8") as file:
        return json.load(file)


ARTIFACTS = _load_json("artefacte.json")
BUILDINGS = _load_json("cladiri.json")


def list_by_room(room_name: str) -> list[dict]:
    """Returneaza artefactele expuse intr-o sala, fara diferenta de majuscule."""
    normalized_room = room_name.casefold()
    return [
        artifact
        for artifact in ARTIFACTS
        if artifact.get("sala", "").casefold() == normalized_room
    ]


def _relevance_score(artifact: dict, query: str) -> int:
    """Calculeaza scorul: un punct/camp potrivit si bonus pentru denumire."""
    search_fields = (
        "denumire",
        "descriere",
        "cultura",
        "provenienta",
        "tip",
        "subtip",
        "sala",
        "perioada",
        "material",
    )
    score = sum(query in str(artifact.get(field, "")).casefold() for field in search_fields)
    if query in str(artifact.get("denumire", "")).casefold():
        score += 2
    return score


def search_catalog(query: str) -> list[dict]:
    """Cauta in catalog si returneaza rezultatele in ordinea relevantei."""
    normalized_query = query.strip().casefold()
    if not normalized_query:
        return []

    scored_results = [
        (artifact, _relevance_score(artifact, normalized_query))
        for artifact in ARTIFACTS
    ]
    return [
        artifact
        for artifact, score in sorted(scored_results, key=lambda item: item[1], reverse=True)
        if score > 0
    ]


def _format_artifact(artifact: dict) -> str:
    """Transforma un artefact intr-un context concis pentru modelul lingvistic."""
    return (
        f"[{artifact['id']}] {artifact['denumire']}\n"
        f"Tip: {artifact['tip']} / {artifact.get('subtip', '—')}\n"
        f"Perioada: {artifact['perioada']} | Cultura: {artifact['cultura']}\n"
        f"Provenienta: {artifact['provenienta']} | Material: {artifact['material']}\n"
        f"Sala: {artifact['sala']}\n"
        f"Descriere: {artifact.get('descriere', '—')}"
    )


def answer_question(question: str) -> str:
    """Cauta indicii in catalog si cere LLM-ului un raspuns documentat."""
    keywords = [
        word.strip("?!.,;:").casefold()
        for word in question.split()
        if len(word.strip("?!.,;:")) > 3
    ]

    found_artifacts: list[dict] = []
    seen_ids: set[str] = set()
    for keyword in keywords:
        for artifact in search_catalog(keyword):
            if artifact["id"] not in seen_ids:
                found_artifacts.append(artifact)
                seen_ids.add(artifact["id"])

    system_prompt = (
        "Esti ghidul digital al Muzeului de Istorie Nationala si Arheologie "
        "Constanta (MINAC). Raspunzi in romana, prietenos, educativ si concis. "
        "Cand mentionezi un artefact din context, include ID-ul sau intre "
        "paranteze drepte."
    )
    if found_artifacts:
        context = "\n\n".join(_format_artifact(item) for item in found_artifacts[:5])
        prompt = (
            f"Intrebare: {question}\n\n"
            f"Artefacte relevante din colectia MINAC:\n{context}\n\n"
            "Raspunde folosind contextul. Daca lipseste o informatie, spune clar acest lucru."
        )
    else:
        prompt = question

    return llm(prompt, system=system_prompt, temperature=0.3)


def _print_room_summary() -> None:
    """Afiseaza numarul de artefacte pentru fiecare sala din catalog."""
    rooms = sorted({artifact.get("sala", "Necunoscuta") for artifact in ARTIFACTS})
    print("Artefacte pe sali:")
    for room in rooms:
        print(f"- {room}: {len(list_by_room(room))}")


def main() -> None:
    # Consola Windows poate porni cu o pagina de cod care nu reda diacritice.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print(f"Catalog incarcat: {len(ARTIFACTS)} artefacte, {len(BUILDINGS)} cladiri.")
    _print_room_summary()
    print("Scrie 'exit' sau 'iesi' pentru inchidere.")

    while True:
        try:
            question = input("\nIntrebare: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nLa revedere!")
            break

        if question.casefold() in {"exit", "iesi", "quit", "q"}:
            print("La revedere!")
            break
        if question:
            print("\nCaut in colectie...")
            print(f"\nGhid MINAC: {answer_question(question)}")


if __name__ == "__main__":
    main()
