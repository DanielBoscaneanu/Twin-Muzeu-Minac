# C03_cot_test.py — experimentul din C03, secțiunea 4.1:
# același calcul, cu și fără „pas cu pas”, pe un model mic rulat local (Ollama).
#
# Cerințe: Ollama pornit și modelul descărcat:  ollama pull llama3.2:3b
# Rulare:  python C03_cot_test.py              (10 rulări pe variantă)
#          python C03_cot_test.py --runs 3 --show   (și răspunsurile brute)
#
# Folosește doar biblioteca standard Python.

import argparse
import json
import re
import urllib.request
from collections import Counter

URL = "http://localhost:11434/api/chat"

Q1 = "Un tren pleacă la 9:35, iar călătoria durează 2 h 50 min. La ce oră ajunge?"
Q2 = ("Un tren pleacă la 22:47. Merge 3 h 38 min până la prima stație, stă 47 min, "
      "apoi merge încă 1 h 55 min. La ce oră ajunge?")

PROBLEME = [("Q1", Q1, "12:25"), ("Q2", Q2, "5:07")]
VARIANTE = [
    ("doar ora", " Răspunde DOAR cu ora, fără nicio explicație."),
    ("pas cu pas", " Gândește pas cu pas, apoi scrie ora finală."),
]


def ask(model: str, prompt: str, temperature: float) -> str:
    """Trimite un singur mesaj la Ollama și întoarce textul răspunsului."""
    body = json.dumps({
        "model": model,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": 400},
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["message"]["content"]


def last_time(text: str) -> str:
    """Extrage ULTIMA oră de forma HH:MM din răspuns, considerată ora finală.

    Atenție: pe răspunsurile „pas cu pas”, ultima oră din text poate fi
    uneori una intermediară — verificați cu --show.
    """
    m = re.findall(r"\b(\d{1,2})[:.](\d{2})\b", text)
    return f"{int(m[-1][0])}:{m[-1][1]}" if m else text[:40].replace("\n", " ")


def main() -> None:
    p = argparse.ArgumentParser(description="CoT vs. răspuns direct pe un model local")
    p.add_argument("--model", default="llama3.2:3b")
    p.add_argument("--runs", type=int, default=10, help="rulări pentru fiecare variantă")
    p.add_argument("--temperature", type=float, default=0.7,
                   help="intenționat > 0, ca să vedem variația")
    p.add_argument("--show", action="store_true", help="afișează și răspunsurile brute")
    args = p.parse_args()

    for name, question, correct in PROBLEME:
        for label, suffix in VARIANTE:
            answers = Counter()
            for i in range(args.runs):
                text = ask(args.model, question + suffix, args.temperature)
                answers[last_time(text)] += 1
                if args.show:
                    print(f"--- {name} / {label} / rularea {i + 1}\n{text.strip()}\n")
            ok = answers.get(correct, 0)
            print(f"{name} {label:10} corecte: {ok}/{args.runs}  (corect {correct})  {dict(answers)}")


if __name__ == "__main__":
    main()
