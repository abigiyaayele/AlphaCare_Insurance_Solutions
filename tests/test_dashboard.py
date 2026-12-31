from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
pytest.importorskip("streamlit")


@pytest.mark.real_data
@pytest.mark.skipif(not (ROOT / "models" / "price.joblib").exists(), reason="run the pipeline")
def test_every_tab_renders_with_real_results(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(ROOT)
    app = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=60).run()
    assert not app.exception
    assert not app.error
    assert app.metric[0].value == "32,114"
    for group in ("area", "gender"):
        app.selectbox[0].select(group).run()
        assert not app.exception
