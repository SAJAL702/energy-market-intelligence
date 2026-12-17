import os
import tempfile
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, DATABASE_URL="",
        ENERGY_DB=tmp+"/ui.sqlite", OLLAMA_MODEL=""):
    app = AppTest.from_file("app.py", default_timeout=120).run()
    assert not app.exception, app.exception
    assert len(app.tabs) == 5
    app.selectbox[1].select("Flat").run()
    assert not app.exception, app.exception
    assert next(m.value for m in app.metric if m.label=="Positions") == "0"
    print("Dashboard and flat strategy passed")

