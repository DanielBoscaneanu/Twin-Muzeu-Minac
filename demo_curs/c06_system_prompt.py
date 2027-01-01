from smolagents import ToolCallingAgent, AgentError

INSTRUCTIUNI = """
Ești un asistent inteligent pentru studenții Universității Ovidius din Constanța.
Îndatoririle tale:
1. Răspunzi la întrebări despre campus, regulamente și activități academice
2. Ajuți studenții să găsească informații relevante
3. Răspunzi EXCLUSIV în limba română
4. Dacă nu știi ceva, spui explicit că nu ai informația și sugerezi unde pot găsi

NU:
- Nu da informații medicale sau juridice concrete
- Nu face rezervări sau plăți
- Nu accesa informații personale ale studenților
"""

from smolagents import tool
from smolagents import ToolCallingAgent, LiteLLMModel
from smolagents import (
    DuckDuckGoSearchTool,    # Căutare web gratuită, fără API key (pachet ddgs)
    WikipediaSearchTool,     # Căutare Wikipedia (pachet wikipedia-api)
    PythonInterpreterTool,   # Execuție cod Python (pentru ToolCallingAgent)
    VisitWebpageTool,        # Citire conținut pagină web (pachet markdownify)
)

@tool
def get_campus_weather(building: str) -> dict:
    """
    Returnează temperatura curentă dintr-o clădire a campusului universitar.

    Args:
        building: Numele clădirii (ex: 'A', 'B', 'AULA', 'BIBLIOTECA')

    Returns:
        Dicționar cu temperatura, umiditatea și starea sistemului HVAC
    """
    # Simulare senzori IoT campus (în realitate: apel API real)
    sensor_data = {
        "A": {"temperature_c": 22.5, "humidity_pct": 55, "hvac": "on"},
        "B": {"temperature_c": 24.1, "humidity_pct": 60, "hvac": "on"},
        "AULA": {"temperature_c": 26.3, "humidity_pct": 70, "hvac": "cooling"},
        "BIBLIOTECA": {"temperature_c": 21.0, "humidity_pct": 45, "hvac": "heating"},
    }

    building_upper = building.upper()
    if building_upper not in sensor_data:
        return {"error": f"Clădire necunoscută: {building}. Disponibile: {list(sensor_data.keys())}"}

    return sensor_data[building_upper]

@tool
def calculate_energy_cost(kwh: float, tariff_ron_per_kwh: float = 0.89) -> dict:
    """
    Calculează costul energetic al consumului.

    Args:
        kwh: Consum în kilowatt-ore
        tariff_ron_per_kwh: Tariful în RON/kWh (default: 0.89 RON)

    Returns:
        Dicționar cu costul total și detalii calcul
    """
    cost = kwh * tariff_ron_per_kwh
    return {
        "consum_kwh": kwh,
        "tarif_ron_kwh": tariff_ron_per_kwh,
        "cost_total_ron": round(cost, 2),
        "cost_total_eur": round(cost / 4.97, 2)
    }

model = LiteLLMModel(
    model_id="ollama_chat/llama3.2:3b",#cand am gresit numele model, a iesit cu AgentExpetion
    api_base="http://localhost:11434",
    num_ctx=8192,   # promptul smolagents are mii de tokeni; contextul implicit Ollama e prea mic
)

# Agent cu tools custom
campus_agent = ToolCallingAgent(
    tools=[get_campus_weather, DuckDuckGoSearchTool()],
    model=model,
    instructions=INSTRUCTIUNI,   # se adaugă la system prompt-ul smolagents
    max_steps=5
)

#result = campus_agent.run(
#    "Ce temperatură este în Aulă? Dacă e peste 25°C, estimează costul "
#    "de a funcționa aerul condiționat 8 ore la 3kW."
#)
#print(result)

#######################
agent = ToolCallingAgent(
    tools=[DuckDuckGoSearchTool()],
    model=model,
    max_steps=5,
    planning_interval=3    # replannifică la fiecare 3 pași (optional)
)
try:
    rez = agent.run("Caută informații despre agenți AI", return_full_result=True)
except AgentError as e:
    # în practică: AgentGenerationError — modelul nu a putut fi apelat (rețea, cheie, Ollama oprit)
    print(f"Eroare agent: {e}")
except Exception as e:
    print(f"Eroare neașteptată: {e}")
else:
    if rez.state == "success":
        print(f"Succes: {rez.output}")
    else:
        # max_steps_error: răspunsul a fost generat fără tools și poate fi inventat
        print("Agentul nu a terminat sarcina în limita de pași.")
