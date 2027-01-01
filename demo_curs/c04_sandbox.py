# demo_curs/c04_sandbox.py
# Sandboxing pentru tool-uri — exemplele din prezentarea Curs 04.
# Nu apelează niciun LLM: arată ce se întâmplă cu argumentele pe care
# un model (sau un atacator, prin prompt injection) le-ar putea trimite.
#
# Rulare (din folderul twin_muzeu/):
#   uv run demo_curs/c04_sandbox.py
#
# Curs 04 — MVMOD.2.1.02 | Universitatea Ovidius Constanța

import ast
import operator
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Calculator cu „listă de caractere permise” + eval — NU e suficient
# ─────────────────────────────────────────────────────────────────────────────

def calculator_naiv(expression: str) -> float:
    """Varianta din suportul de curs: filtrează caracterele, apoi eval()."""
    allowed_chars = set("0123456789+-*/()., ")
    if not all(c in allowed_chars for c in expression):
        raise ValueError(f"Expresie invalidă: {expression}")
    return eval(expression)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Calculator cu ast — listă albă de NODURI, nu de caractere
# ─────────────────────────────────────────────────────────────────────────────

OPERATORI = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}
MAX_LUNGIME = 100          # limităm și dimensiunea intrării
MAX_VALOARE = 1e12         # și mărimea rezultatelor intermediare

def safe_eval(expression: str) -> float:
    """Evaluează NUMAI numere, + - * / și paranteze. Orice alt nod e respins."""
    if len(expression) > MAX_LUNGIME:
        raise ValueError("Expresie prea lungă")
    arbore = ast.parse(expression, mode="eval")   # parsează, NU execută

    def evalueaza(nod):
        if isinstance(nod, ast.Expression):
            return evalueaza(nod.body)
        if isinstance(nod, ast.Constant) and type(nod.value) in (int, float):
            return nod.value
        if isinstance(nod, ast.BinOp) and type(nod.op) in OPERATORI:
            rezultat = OPERATORI[type(nod.op)](evalueaza(nod.left), evalueaza(nod.right))
        elif isinstance(nod, ast.UnaryOp) and type(nod.op) in OPERATORI:
            rezultat = OPERATORI[type(nod.op)](evalueaza(nod.operand))
        else:
            # Pow, Call, Name, Attribute, Subscript... — tot ce nu e pe listă
            nume = type(getattr(nod, "op", nod)).__name__
            raise ValueError(f"Operație nepermisă: {nume}")
        if abs(rezultat) > MAX_VALOARE:
            raise ValueError("Rezultat prea mare")
        return rezultat

    return evalueaza(arbore)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Citirea unui fișier — calea trebuie să rămână în folderul permis
# ─────────────────────────────────────────────────────────────────────────────

FOLDER_PERMIS = (Path(__file__).resolve().parent.parent / "date").resolve()

def read_file_naiv(path: str) -> str:
    """Citește orice cale primită — și '../.env' (cheia API!)."""
    return (FOLDER_PERMIS / path).read_text(encoding="utf-8")[:80]

def read_file_sigur(path: str) -> str:
    """Rezolvă calea completă și verifică să fie în FOLDER_PERMIS."""
    cale = (FOLDER_PERMIS / path).resolve()
    if not cale.is_relative_to(FOLDER_PERMIS):          # Python 3.9+
        raise PermissionError(f"Acces refuzat în afara folderului date/: {path}")
    if cale.suffix not in {".json", ".txt"}:
        raise PermissionError(f"Tip de fișier nepermis: {cale.suffix}")
    return cale.read_text(encoding="utf-8")[:80]


def incearca(functie, argument):
    """Rulează și afișează rezultatul sau eroarea, fără să oprească demo-ul."""
    try:
        rezultat = functie(argument)
        print(f"  {functie.__name__}({argument!r}) → {rezultat!r}")
    except Exception as e:
        print(f"  {functie.__name__}({argument!r}) → {type(e).__name__}: {e}")


if __name__ == "__main__":
    print("1. Calculator: filtru de caractere + eval")
    incearca(calculator_naiv, "(120 - 35) * 1.19")
    incearca(calculator_naiv, "__import__('os')")      # respins: caractere nepermise
    # Trece filtrul: '*' e permis, deci și '**' (ridicare la putere).
    # 9**9**9 are sute de milioane de cifre — calculul ar bloca procesul,
    # de aceea NU îl rulăm; arătăm doar că filtrul îl lasă să treacă.
    expr = "9**9**9"
    trece = all(c in set("0123456789+-*/()., ") for c in expr)
    print(f"  filtrul de caractere acceptă {expr!r}? {trece}  ← eval ar bloca procesul")

    print("\n2. Calculator cu ast (listă albă de noduri)")
    incearca(safe_eval, "(120 - 35) * 1.19")
    incearca(safe_eval, "9**9**9")                     # Pow nu e pe listă
    incearca(safe_eval, "__import__('os').getcwd()")   # Call nu e pe listă
    incearca(safe_eval, "1e11 * 1e11")                 # limită de mărime

    print("\n3. Citirea fișierelor")
    incearca(read_file_naiv, "artefacte.json")
    incearca(read_file_naiv, "../config.py")           # iese din date/
    incearca(read_file_sigur, "artefacte.json")
    incearca(read_file_sigur, "../config.py")
    incearca(read_file_sigur, "../../twin_muzeu/.env")
