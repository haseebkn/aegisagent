"""Exercise the real dashboard against an isolated, already-built synthetic demo.

Run by scripts.demo in a child process so configuration and Streamlit caches do
not leak between tests. No narrative-provider calls or RGS decisions are made.
"""
import io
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
        from scripts.evidence import EvidenceStore

        dashboard = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(dashboard), default_timeout=180).run()

        def healthy():
            assert not app.exception, [item.message for item in app.exception]
            assert not app.error, [item.value for item in app.error]

        def button(label):
            return next((item for item in app.button if item.label == label), None)

        def select(label, index):
            next(item for item in app.selectbox if item.label == label).select_index(index).run()
            healthy()

        def rationale(label):
            return next(item for item in app.text_area if item.label == label)

        def assign():
            rationale("Assignment rationale").set_value(
                "Scripted synthetic demonstration of the investigator assignment workflow."
            )
            button("Assign to Me & Start Review").click().run()
            healthy()

        def enter_disposition():
            app.radio[0].set_value("RGS reached")
            rationale("Decision rationale").set_value(
                "A draft decision entered only for this case and version."
            ).run()
            healthy()

        def empty_disposition():
            assert app.radio[0].value is None
            assert not rationale("Decision rationale").value
            assert app.session_state.narrative is None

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
        store = CaseStore()
        case, = store.list_cases()
        if len(picker.options) > 1:
            rationale("Assignment rationale").set_value("Only for the first transaction.").run()
            select("Choose Transaction", 1)
            button("Create Investigation Case").click().run()
            healthy()
            assert not rationale("Assignment rationale").value
            assign()
            select("Choose Transaction", 0)
        assign()
        button("Verify Case & Evidence Integrity").click().run()
        healthy()
        case = store.get_case(case.case_id)
        assert case.status == "under_review" and store.verify_integrity(case.case_id)["ok"]

        enter_disposition()
        app.session_state.narrative = "Only for this reviewer."
        select("Local demo role", 1)
        empty_disposition()
        rationale("Decision rationale").set_value("A rationale alone cannot select a disposition.")
        button("Save RGS Disposition").click().run()
        assert not app.exception and any("Select a disposition" in item.value for item in app.error)
        assert store.get_case(case.case_id) == case
        if len(picker.options) > 1:
            enter_disposition()
            app.session_state.narrative = "Only for the first case."
            select("Choose Transaction", 1)
            empty_disposition()
            select("Choose Transaction", 0)

        # A concurrent attachment must invalidate a click from the old screen,
        # even though Streamlit re-reads the latest version before handling it.
        enter_disposition()
        receipt = EvidenceStore().preserve_text(
            case_id=case.case_id, evidence_type="model_observation", content="new information"
        )
        updated = store.attach_evidence(
            case.case_id, receipt=receipt, expected_version=case.version,
        )
        button("Save RGS Disposition").click().run()
        healthy()
        assert store.get_case(case.case_id) == updated
        assert button("Save RGS Disposition") is None
        button("Review updated case").click().run()
        healthy()
        empty_disposition()
        assert store.verify_integrity(case.case_id)["ok"]

        if len(picker.options) > 2:
            other = store.create_alert_case(
                trans_num=picker.options[2].split(" - $", 1)[0],
                model_score=0.99, threshold=0.8, model_version="previous-model",
            )
            select("Choose Transaction", 2)
            assert any("different model result" in item.value for item in app.warning)
            assert button("Assign to Me & Start Review") is None
            store.start_review(
                other.case_id, rationale="Historical assignment under the previous model.",
                expected_version=other.version,
            )
            app.run()
            healthy()
            assert any("different model result" in item.value for item in app.warning)
            assert button("Save RGS Disposition") is None
            assert button("Generate Narrative Draft 🚀") is None
        # Exercise the real generation verdict and save flow with a local refusal.
        select("Choose Transaction", 0)
        with patch.dict(os.environ, COMPLIANCE_S3_BUCKET=""), patch("scripts.sar_agent.boto3.client") as bedrock:
            bedrock.return_value.invoke_model.side_effect = lambda **kwargs: {
                "body": io.BytesIO(b'{"content":[{"text":"I cannot assist with this request."}]}')
            }
            button("Generate Narrative Draft 🚀").click().run()
            assert not app.exception
            assert bedrock.return_value.invoke_model.call_count == 4
            assert any("Draft rejected" in item.value for item in app.error)
            assert not button("Validate & Save Draft 🔒")
            assert not any("draft generated" in item.value for item in app.success)
            assert not any("I cannot assist" in item.value for item in app.markdown)
            button("Preserve Rejected Response in Quarantine").click().run()
            assert not app.exception
            assert any("preserved in quarantine" in item.value for item in app.warning)
            assert app.session_state.narrative is None
            assert any(item.evidence_type == "narrative_quarantine" for item in store.list_evidence(case.case_id))
            assert store.verify_integrity(case.case_id)["ok"]
        print("Dashboard smoke passed: review, isolation, stale actions, provenance, quarantine. No cloud calls.")


if __name__ == "__main__":
    main()
