"""Listează vizitatorii care au un tur salvat și starea lor cea mai recentă."""

import os
import sqlite3
import sys
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

ROOT = Path(__file__).resolve().parent.parent
DB = Path(os.environ.get("MINAC_CHECKPOINT_DB", str(ROOT / ".langgraph" / "tururi_l07.sqlite3")))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if not DB.is_file():
        print("Nu există încă tururi salvate.")
        return
    with sqlite3.connect(str(DB), check_same_thread=False) as conn:
        saver = SqliteSaver(conn)
        seen = set()
        for item in saver.list(None):
            config = item.config["configurable"]
            thread_id = config["thread_id"]
            if config.get("checkpoint_ns", "") or thread_id in seen:
                continue
            values = item.checkpoint.get("channel_values", {})
            # Checkpoint-urile intermediare fără starea turului nu sunt vizitatori.
            if "current_room" not in values:
                continue
            seen.add(thread_id)
            print(f"Vizitator: {thread_id}")
            print(f"  Sala curentă: {values.get('current_room', 'necunoscută')}")
            print(f"  Săli vizitate: {', '.join(values.get('visited_rooms', [])) or 'niciuna'}")
            print(f"  Artefacte prezentate: {', '.join(values.get('artifacts_viewed', [])) or 'niciunul'}")
            print(f"  Mesaje schimbate: {len(values.get('messages', []))}\n")
        if not seen:
            print("Nu există încă tururi salvate.")


if __name__ == "__main__":
    main()
