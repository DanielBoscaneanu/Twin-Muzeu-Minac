"""E01 - Agent conversational MINAC cu memorie de sesiune gestionata.

Rulare din radacina proiectului:
    uv run teme/E01_scaffold.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path


# Fisierul este in teme/, iar config.py este in radacina twin_muzeu/.
BASE_DIR = Path(__file__).parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import llm


class ConversationMemory:
    """Pastreaza doar ultimele N perechi utilizator/asistent."""

    def __init__(self, max_turns: int = 5) -> None:
        if max_turns < 1:
            raise ValueError("max_turns trebuie sa fie cel putin 1.")

        self.max_turns = max_turns
        self.turns: list[tuple[str, str]] = []

    def add(self, user_msg: str, assistant_msg: str) -> None:
        """Adauga o tura si elimina automat turele prea vechi."""
        self.turns.append((user_msg, assistant_msg))
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]

    def get_history(self) -> list[dict[str, str]]:
        """Returneaza turele in formatul role/content folosit de chat-uri."""
        history: list[dict[str, str]] = []
        for user_msg, assistant_msg in self.turns:
            history.extend(
                [
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg},
                ]
            )
        return history

    def save_to_file(self) -> str:
        """Exporta fereastra curenta de conversatie in directorul de rulare."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"conversatie_{timestamp}.json"
        with Path(filename).open("w", encoding="utf-8") as file:
            json.dump(self.turns, file, ensure_ascii=False, indent=2)
        return filename

    def reset(self) -> None:
        """Golește memoria sesiunii curente."""
        self.turns.clear()


class GhidAgent:
    """Ghid conversational care foloseste numai fereastra recenta de memorie."""

    def __init__(self) -> None:
        self.memory = ConversationMemory()
        self.system = (
            "Esti ghidul digital al Muzeului de Istorie Nationala si Arheologie "
            "Constanta (MINAC). Raspunzi in romana, prietenos, educativ si concis. "
            "Foloseste contextul conversatiei recente pentru a intelege referintele "
            "precum «prima dintre ele»; daca referinta nu apare in memorie, cere "
            "clarificari."
        )

    def respond(self, user_input: str) -> str:
        """Construieste contextul recent, cere raspunsul LLM-ului si memoreaza tura."""
        history = self.memory.get_history()
        history_text = "\n".join(
            f"{message['role'].capitalize()}: {message['content']}"
            for message in history
        )
        prompt = (
            "Istoric recent al conversatiei:\n"
            f"{history_text or '(inceput de conversatie)'}\n\n"
            f"Utilizator: {user_input}\n"
            "Asistent:"
        )
        response = llm(prompt, system=self.system, temperature=0.7, max_tokens=512)
        self.memory.add(user_input, response)
        return response

    def run(self) -> None:
        """Ruleaza interfata interactiva si comenzile save/reset/exit."""
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")

        print("=== E01 - Agent Conversational MINAC ===")
        print("Comenzi: save (export), reset (memorie noua), exit (inchidere).")
        print(f"Memoria pastreaza ultimele {self.memory.max_turns} ture.\n")

        while True:
            try:
                user_input = input("Tu: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nLa revedere!")
                break

            command = user_input.casefold()
            if command in {"exit", "iesi", "quit", "q"}:
                print("La revedere!")
                break
            if command == "save":
                print(f"Conversație salvată în: {self.memory.save_to_file()}")
                continue
            if command == "reset":
                self.memory.reset()
                print("Memoria conversației a fost golită.")
                continue
            if not user_input:
                continue

            print("\nGhid MINAC: " + self.respond(user_input) + "\n")


if __name__ == "__main__":
    GhidAgent().run()
