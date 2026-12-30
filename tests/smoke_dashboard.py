"""Exercise the real dashboard against an isolated, already-built synthetic demo.

Run by scripts.demo in a child process so configuration and Streamlit caches do
not leak between tests. No narrative-provider calls or RGS decisions are made.
"""
import tempfile
from pathlib import Path
import os
from unittest.mock import patch


def main():
    with tempfile.TemporaryDirectory() as temporary:
        # Dashboard actions use disposable cases, even when rerun manually.
        os.environ["AEGIS_CASE_DB_PATH"] = str(Path(temporary) / "cases.sqlite3")
        os.environ["AEGIS_EVIDENCE_DIR"] = str(Path(temporary) / "evidence")
        from streamlit.testing.v1 import AppTest
        from scripts.case_management import CaseStore

        dashboard = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(dashboard), default_timeout=180).run()

        def healthy():
            assert not app.exception, [item.message for item in app.exception]
            assert not app.error, [item.value for item in app.error]

        def button(label):
            return next((item for item in app.button if item.label == label), None)

        healthy()
        if "MODELS_ARTIFACTS_DIR" in os.environ:
            from scripts.config import resolve_model_dir

            single = (resolve_model_dir() / "detector.joblib").exists()
            assert any(item.label == "Raw detector score" for item in app.metric) == single
            assert any("Base model scores" in item.value for item in app.markdown) != single
        picker = next(item for item in app.selectbox if item.label == "Choose Transaction")
        assert picker.options, "The dashboard must offer actual model alerts"
        create = button("Create Investigation Case")
        assert create is not None, "The highest-scoring actual alert must be selected by default"
        with patch.object(CaseStore, "_initialize", side_effect=AssertionError("Repeated setup")):
            create.click().run()
        healthy()
        next(item for item in app.text_area if item.label == "Assignment rationale").set_value(
            "Scripted synthetic demonstration of the investigator assignment workflow."
        )
        button("Assign to Me & Start Review").click().run()
        healthy()
        button("Verify Case & Evidence Integrity").click().run()
        healthy()
        cases = CaseStore().list_cases()
        assert len(cases) == 1 and cases[0].status == "under_review"
        assert CaseStore().verify_integrity(cases[0].case_id)["ok"]
        print("Dashboard smoke passed: render, select, create, assign, verify; no cloud calls.")


if __name__ == "__main__":
    main()
