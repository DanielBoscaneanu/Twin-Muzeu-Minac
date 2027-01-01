"""Laboratorul 5: calibrarea pragului și filtrarea după sursă."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory import rag

INTREBARI = [
    (True, 'Ce instrumente medicale romane are muzeul?'),
    (True, 'Ce privilegii a acordat Mircea cel Bătrân negustorilor din Chilia?'),
    (True, 'Ce știi despre cetatea Histria?'),
    (True, 'Ce monede sunt în colecție?'),
    (True, 'Ce artefacte din cultura Coslogeni sunt în colecție?'),
    (False, 'Care este programul de vizitare al muzeului?'),
    (False, 'Cât costă biletul de intrare la muzeu?'),
    (False, 'Există parcare pentru vizitatorii muzeului?'),
    (False, 'Ce meniu are cafeneaua muzeului?'),
    (False, 'Se pot cumpăra bilete online pentru muzeu?'),
]


def main() -> None:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    print('Exercițiul 1: similaritatea primului rezultat')
    print('Eticheta se referă la întrebare, nu garantează relevanța primului rezultat; verificați fișa.\n')
    for has_answer, question in INTREBARI:
        results = rag.search(question, n_results=1)
        label = 'cu răspuns' if has_answer else 'fără răspuns'
        if results:
            first = results[0]
            print(f"[{label}] {first['similarity']:.3f} | {first['id']} | {question}")
            print(f"  Primul rezultat: {first['metadata']['nume']} ({first['metadata']['sursa']})")
        else:
            print(f'[{label}] niciun rezultat | {question}')
    print('\nComparați scorurile și alegeți pragul după rezultate; 0.40 nu este universal.')
    print('\nExercițiul 2: căutare numai în documente.txt')
    for item in rag.search('Ce spun documentele despre genovezi?', n_results=3, sursa='documente.txt'):
        print(f"{item['id']} | {item['similarity']:.3f} | {item['metadata']['sursa']} | {item['metadata']['nume']}")


if __name__ == '__main__':
    main()
