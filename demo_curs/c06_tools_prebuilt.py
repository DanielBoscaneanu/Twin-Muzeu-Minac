from smolagents import ToolCallingAgent, LiteLLMModel
from smolagents import (
    DuckDuckGoSearchTool,    # Căutare web gratuită, fără API key (pachet ddgs)
    WikipediaSearchTool,     # Căutare Wikipedia (pachet wikipedia-api)
    PythonInterpreterTool,   # Execuție cod Python (pentru ToolCallingAgent)
    VisitWebpageTool,        # Citire conținut pagină web (pachet markdownify)
)

# Ollama trebuie să ruleze local: ollama serve
# Model instalat anterior: ollama pull llama3.2:3b
model = LiteLLMModel(
    model_id="ollama_chat/llama3.2:3b",
    api_base="http://localhost:11434",
    num_ctx=8192,   # promptul smolagents are mii de tokeni; contextul implicit Ollama e prea mic
)
#uv add ddgs
#uv add wikipedia-api
tools = [
    DuckDuckGoSearchTool(),
    WikipediaSearchTool(language="ro"),  # Wikipedia în română
    VisitWebpageTool(),
]

agent = ToolCallingAgent(tools=tools, model=model, max_steps=8)

# Agent de cercetare complet
result = agent.run(
    "Caută informații despre Digital Twins în industrie și rezumă "
    "cele mai importante aplicații în 5 puncte."
)
print(result)


result = agent.run("Explică ce este un agent AI în 3 propoziții.")
print(result)