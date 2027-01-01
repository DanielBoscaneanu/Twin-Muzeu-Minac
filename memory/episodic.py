# memory/episodic.py
# Memoria episodică a ghidului MINAC: un jurnal JSONL, câte o linie pentru fiecare episod.
# Laboratorul 5 — MVMOD.2.1.02 | Universitatea Ovidius Constanța
#
# Episodic = CE s-a întâmplat și CÂND („ieri, la 14:32, vizitatorul a întrebat de
# instrumente medicale și am găsit ARH-013”). Semantic (rag.py) = CE știe agentul,
# fără dată. Vezi C05, Partea 8.

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JURNAL_IMPLICIT = ROOT / "jurnal.jsonl"


class EpisodicMemory:
    def __init__(self, path: str | Path = JURNAL_IMPLICIT):
        self.path = Path(path)

    def save(self, action: str, result: str, context: str = "") -> None:
        """
        Adaugă un episod la finalul jurnalului.
        JSONL: scriem o linie nouă, fără să citim și să rescriem tot fișierul.
        """
        entry = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "action": action,      # ce a făcut agentul (ex. "answer_with_rag")
            "result": result,      # ce a obținut (ex. "ARH-013, ARH-014")
            "context": context,    # ce a declanșat acțiunea (ex. întrebarea vizitatorului)
        }
        with self.path.open("a", encoding="utf-8") as f:
            # ensure_ascii=False — diacriticele rămân lizibile în fișier
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def load_recent(self, n: int = 10) -> list[dict]:
        """Ultimele n episoade (sau [] dacă jurnalul nu există încă)."""
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines[-n:] if line.strip()]

    def format_recent(self, n: int = 5) -> str:
        """
        Ultimele n episoade ca text pentru system prompt.
        Episoadele intră în working memory: costă tokeni ca orice context — de aceea n mic.
        """
        return "\n".join(f"- {e['timestamp'][:16]}: {e['context']} → {e['result']}"
                         for e in self.load_recent(n))
