from langchain_core.tracers.run_collector import RunCollectorCallbackHandler

from agentscoop import demo


def test_demo_passes_callbacks_to_tools_and_streaming_model():
    recorder = RunCollectorCallbackHandler()
    answer = demo.run_demo(callbacks=[recorder], delay=0)

    (root,) = recorder.traced_runs
    assert root.name == "stargazing"
    assert [(run.run_type, run.name) for run in root.child_runs] == [
        ("llm", "night-sky"),
        ("tool", "cloud_cover"),
        ("tool", "moonset"),
        ("llm", "night-sky"),
    ]
    events = root.child_runs[-1].events
    chunks = [e["kwargs"]["token"] for e in events if e["name"] == "new_token"]
    assert len(chunks) > 1
    assert "".join(chunks) == answer
    assert "22:00" in answer and "5%" in answer


def test_agent_uses_both_tool_results(monkeypatch):
    monkeypatch.setitem(demo.MOONSET, demo.SITE, "22:45")
    monkeypatch.setitem(demo.CLOUDS, demo.SITE, {"22:00": 1, "23:00": 7, "23:30": 8})
    answer = demo.run_demo(delay=0)
    assert "23:00" in answer and "7%" in answer
