# Twin Muzeu MINAC

Proiect pentru laboratoarele de Agenți în Inteligența Artificială: un ghid digital
pentru Muzeul de Istorie Națională și Arheologie Constanța (MINAC).

## Organizare

- `agents/ghid_langgraph.py` — ghidul principal L07, cu tur pe săli și memorie SQLite.
- `agents/admin_tururi.py` — afișează tururile salvate.
- `agents/arhiva/` — implementările ghidurilor L01–L06, păstrate pentru laboratoare.
- `agents/ghid_v*.py`, `agents/ghid_smolagents.py` — puncte de intrare compatibile cu comenzile și importurile anterioare; implementările sunt în `agents/arhiva/`.
- `date/` — catalogul și documentele muzeului.
- `memory/` — indexarea RAG și memoria episodică folosite în laboratoarele anterioare.
- `demo_curs/`, `cursuri/`, `teme/` — exemple, materiale și lucrări pentru fiecare laborator.
- `config.py` — configurarea furnizorului LLM; `.env` conține cheia locală și nu se publică.

Versiunile arhivate nu sunt toate înlocuite de L07: de exemplu, L05 folosește
RAG, iar L06 demonstrează smolagents. Ele rămân disponibile pentru comparații.

## Rulare

Din directorul `twin_muzeu/`:

```powershell
uv run python -X utf8 agents/ghid_langgraph.py --chat
uv run python -X utf8 agents/admin_tururi.py
```

Folosește același ID de vizitator pentru a continua un tur salvat. Pentru un
test offline al stării și persistenței, fără apel LLM:

```powershell
uv run python -X utf8 demo_curs/test_l07_offline.py
```

Comenzile vechi rămân disponibile, de exemplu:

```powershell
uv run python -X utf8 agents/ghid_v5.py
uv run python -X utf8 agents/ghid_smolagents.py --pasi "Ce inscripții dedicate lui Zeus are muzeul?"
```

Dependențele sunt în `pyproject.toml`. Căutarea RAG poate descărca modelul de
embeddings la prima rulare; ghidurile care folosesc Groq necesită configurarea
cheii în `.env`. Baza locală `.chromadb/`, checkpoint-urile `.langgraph/`,
jurnalul și fișierele temporare Word nu trebuie comise în Git.
