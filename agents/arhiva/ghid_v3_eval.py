"""Laboratorul 3: evaluarea și îmbunătățirea unui răspuns ReAct."""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ghid_v1 import ARTIFACTS
from ghid_v3 import run_react_agent, search_artifacts, tool_found_data
from config import MODEL_TEXT, client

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
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for question in TEST_QUESTIONS:
        final = run_with_eval(question)
        print(f"\nRĂSPUNS FINAL:\n{final}\n" + "─" * 60)
