# Twin Muzeu MINAC

Proiect pentru laboratoarele de Agenti in Inteligenta Artificiala: un ghid digital
pentru Muzeul de Istorie Nationala si Arheologie Constanta (MINAC).

## Organizare

```text
twin_muzeu/
├── agents/             # laboratoare si versiunile ghidului
│   └── ghid_v1.py
├── date/               # catalogul local si documentele primite
├── teme/               # rezolvarile temelor individuale
│   └── E01_scaffold.py
├── config.py           # configurarea furnizorului LLM
└── .env                # cheia Groq locala (nu se publica)
```

## Rulare

Activeaza mediul virtual si ruleaza din radacina proiectului:

```powershell
uv run agents/ghid_v1.py
uv run teme/E01_scaffold.py
```

Tema E01 are comenzile `save`, `reset` si `exit`. Comanda `save` creeaza in
directorul curent un fisier `conversatie_YYYYMMDD_HHMMSS.json`; aceste exporturi
locale sunt ignorate de Git.

## Git

Nu adauga niciodata `.env` sau `.venv` in Git. Inainte de un commit:

```powershell
git status
git add agents/ teme/ README.md .gitignore
git commit -m "Descriere clara a modificarii"
```
