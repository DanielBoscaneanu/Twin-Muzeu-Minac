import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

if '--child' in sys.argv:
    sys.path.insert(0, 'agents')
    import ghid_langgraph as g
    summary = g.get_tour_summary('l07-test-vizitator')
    assert 'Sala Lapidarium' in summary and 'ARH-003' in summary
    print('Starea s-a păstrat după repornirea procesului.')
    raise SystemExit(0)

with tempfile.TemporaryDirectory(prefix='l07_verificare_') as tmp:
    os.environ['MINAC_CHECKPOINT_DB'] = str(Path(tmp) / 'test.sqlite3')
    sys.path.insert(0, 'agents')
    import ghid_langgraph as g
    from langchain_core.messages import AIMessage

    assert g.SALI_MUZEU['Sala Lapidarium'] == 'inscripții'
    assert '[INS-001]' in g.search_inscriptions_lc.invoke({'keyword': 'Zeus'})
    assert '[INS-007]' in g.search_inscriptions_lc.invoke({'keyword': 'zeus'})
    assert 'Inscripții găsite: 10' in g.search_inscriptions_lc.invoke({'keyword': ''})
    assert g.search_inscriptions_lc.invoke({'keyword': 'cuvant-inexistent'}).startswith('Nu am găsit')
    assert g.search_inscriptions_lc.invoke({'keyword': '  '}).startswith('Inscripții găsite: 10')

    class FakeModel:
        def __init__(self): self.n = 0
        def invoke(self, messages):
            self.n += 1
            if self.n == 1:
                return AIMessage(content='', tool_calls=[{'name':'change_room','args':{'destination':'Sala Lapidarium'},'id':'room'}])
            if self.n == 3:
                return AIMessage(content='', tool_calls=[{'name':'get_details_lc','args':{'artifact_id':'ARH-003'},'id':'artifact'}])
            return AIMessage(content='Răspuns simulat')

    with patch.object(g, 'llm_with_tools', FakeModel()):
        assert g.run_tour('Mergem la Lapidarium', 'l07-test-vizitator') == 'Răspuns simulat'
        assert g.run_tour('Descrie o piesă', 'l07-test-vizitator') == 'Răspuns simulat'
    state = g.app.get_state({'configurable': {'thread_id':'l07-test-vizitator'}}).values
    assert state['current_room'] == 'Sala Lapidarium'
    assert state['visited_rooms'] == ['Sala Lapidarium']
    assert state['artifacts_viewed'] == ['ARH-003']
    assert len(state['messages']) == 8

    # Nicio modificare de stare pentru tool-uri cu argumente invalide.
    bad_calls = AIMessage(content='', tool_calls=[
        {'name':'change_room','args':{'destination':'Sala inexistentă'},'id':'bad-room'},
        {'name':'get_details_lc','args':{'artifact_id':'ARH-999'},'id':'bad-artifact'},
    ])
    class BadModel:
        def __init__(self): self.n = 0
        def invoke(self, messages):
            self.n += 1
            return bad_calls if self.n == 1 else AIMessage(content='Răspuns simulat')
    with patch.object(g, 'llm_with_tools', BadModel()):
        g.run_tour('Cerere invalidă', 'l07-test-vizitator')
    after = g.app.get_state({'configurable': {'thread_id':'l07-test-vizitator'}}).values
    assert after['current_room'] == 'Sala Lapidarium'
    assert after['visited_rooms'] == ['Sala Lapidarium']
    assert after['artifacts_viewed'] == ['ARH-003']

    # Rezerva nu execută un tool propus când limita este atinsă.
    pending = AIMessage(content='', tool_calls=[{'name':'change_room','args':{'destination':'Sala Romană'},'id':'not-executed'}])
    state['messages'].append(pending)
    state['iteration'] = g.MAX_PASI
    assert g.should_continue(state) == 'rezerva'
    assert 'current_room' not in g.rezerva_node(state)

    child = subprocess.run([sys.executable, '-X', 'utf8', '-B', __file__, '--child'], capture_output=True, text=True, encoding='utf-8', env=os.environ.copy(), check=True)
    print(child.stdout.strip())
    admin = subprocess.run([sys.executable, '-X', 'utf8', '-B', 'agents/admin_tururi.py'], capture_output=True, text=True, encoding='utf-8', env=os.environ.copy(), check=True)
    assert 'l07-test-vizitator' in admin.stdout and 'Sala Lapidarium' in admin.stdout and 'ARH-003' in admin.stdout
    print('Administrare: vizitatorul și starea apar în rezumat.')
    g._sqlite_connection.close()
print('L07: teste reale LangGraph/SQLite cu model simulat: OK.')
