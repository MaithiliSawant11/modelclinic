"""Verify that every answer, chart and warning belongs to the active report."""

from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from assistant import explain, check_groq_connection, scores
from storage import History
from retrieval import embed, chunks_from_notebook, search, VERSION
import tempfile
import os
import json
from dashboard import build_report

ROOT = Path(__file__).parent
SAMPLE = (ROOT / "examples" / "fit_before_split.ipynb").read_bytes()
DATA = (ROOT / "examples" / "synthetic_events.csv").read_bytes()


class DashboardTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.env = patch.dict(os.environ, MODELCLINIC_HOME=folder.name, MODELCLINIC_LOCAL="1")
        self.env.start()
        self.addCleanup(self.env.stop)
        self.store = History(Path(folder.name)/"test.sqlite")
        self.report = build_report(SAMPLE, DATA, "success", "partition", "prediction")
        chunks = chunks_from_notebook(SAMPLE)
        embed(chunks)
        self.run_id = self.store.save("notebook", "test", self.report, chunks, VERSION)

    def test_baseline_and_predictions_use_separate_counts(self):
        report = build_report(SAMPLE, DATA, "success", "partition", "prediction")
        result = report["dataset"]["evaluation"]
        self.assertEqual(result["matrix"], [[0, 1], [0, 9]])
        self.assertIsNone(result["classes"][0]["precision"])
        self.assertEqual(result["classes"][0]["recall"], 0)
        self.assertIn("fit_transform", report["notebook"]["findings"][0]["fit"]["snippet"])
        self.assertIn("matches the baseline", explain(report, "Accuracy?", self.store, self.run_id)["text"])

    def test_predicted_only_label(self):
        data = b"x,y,set,guess\n0,a,train,\n1,a,test,b\n2,a,test,a\n"
        report = build_report(SAMPLE, data, "y", "set", "guess")
        classes = report["dataset"]["evaluation"]["classes"]
        self.assertEqual(classes[0]["recall"], 0.5)
        self.assertIsNone(classes[1]["recall"])

    def test_evidence_scope_and_deletion(self):
        other = self.store.save("other", "test", self.report, [], VERSION)
        self.assertEqual(self.store.keywords(other,"StandardScaler"), {})
        for method in ("FTS5", "MiniLM", "Hybrid", "CodeBERT"):
            results = search(self.store, self.run_id, "StandardScaler", method, "Preprocessing leakage")
            self.assertIn(3, [row["cell"] for row in results])
            self.assertTrue(all(row["run"] == self.run_id for row in results))
        self.store.delete(self.run_id)
        self.assertFalse(self.store.read_chunks(self.run_id))
        self.assertFalse(self.store.keywords(self.run_id, "StandardScaler"))
        self.assertEqual(self.store.load(other), self.report)

    def test_chat_guard_and_provider_errors(self):
        with patch("assistant.request_model", return_value={"content": "Fit on all rows before splitting."}):
            result = explain(self.report, "Where did I scale?", self.store, self.run_id, "Ollama")
            self.assertIn("fit on training rows", result["text"])
            self.assertNotIn("all rows", result["text"])
        with patch("assistant.request_model", side_effect=TimeoutError):
            result = explain(self.report, "feature overlap", self.store, self.run_id, "Groq")
            self.assertIn("1 of 10", result["text"])
            self.assertIn("Offline", result["route"])

    def test_groq_request_and_tool_response(self):
        messages = [{"tool_calls": [{"function": {"name": "scores"}}]},
                    {"content": "The classifier matches the 90% baseline. [Audit]"}]
        with patch("assistant.requests.post") as network:
            network.return_value.status_code = 200
            network.return_value.json.side_effect = [
                {"choices": [{"message": m}]} for m in messages
            ]
            result = explain(self.report, "How good are my predictions?", self.store, self.run_id, "Groq", "dummy")
            self.assertEqual(result["route"], "Groq · RAG")
            first, last = [call.kwargs for call in network.call_args_list]
            self.assertIn("tools", first["json"])
            self.assertIn("fit_transform", json.dumps(last["json"]))
            self.assertNotIn("75,120", json.dumps(last["json"]))
            self.assertEqual(last["headers"]["Authorization"], "Bearer dummy")
            self.assertFalse(last["allow_redirects"])

    def test_groq_connection_check(self):
        with patch("assistant.requests.post") as network:
            network.return_value.status_code = 200
            network.return_value.json.return_value = {"choices": [{"message": {"content": "Hi"}}]}
            self.assertTrue(check_groq_connection("dummy")[0])
            self.assertEqual(len(network.call_args.kwargs["json"]["messages"]), 1)
            self.assertNotIn("fit_transform", json.dumps(network.call_args.kwargs["json"]))
            network.return_value.status_code = 403
            self.assertIn("HTTP 403", check_groq_connection("dummy")[1])
            result = explain(self.report, "accuracy", self.store, self.run_id, "Groq", "dummy")
            self.assertEqual(result["route"], "Groq HTTP 403 · Offline")

    def test_groq_sidebar_saved_key_and_override(self):
        with patch.dict(os.environ, GROQ_API_KEY="saved-test-key"):
            with patch("assistant.requests.post") as network:
                network.return_value.status_code = 200
                network.return_value.json.return_value = {"choices": [{"message": {"content": "Hi"}}]}
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()
                app.selectbox[0].set_value("Groq").run()
                next(b for b in app.button if b.label == "Test Groq connection").click().run()
                self.assertTrue(app.success)
                self.assertEqual(network.call_args.kwargs["headers"]["Authorization"], "Bearer saved-test-key")
                next(c for c in app.checkbox if c.label == "Use a different API key").check().run()
                next(t for t in app.text_input if t.label == "Groq API key").set_value("override-key").run()
                next(b for b in app.button if b.label == "Test Groq connection").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(network.call_args.kwargs["headers"]["Authorization"], "Bearer override-key")

    def test_accuracy_trust_uses_audit_evidence(self):
        self.assertIn("Do not treat this accuracy as independent validation", scores(self.report))
        clean = build_report(SAMPLE, b"x,y,set,guess\n0,a,train,\n1,b,train,\n2,a,test,a\n3,b,test,b\n", "y", "set", "guess")
        clean["notebook"]["findings"] = []
        self.assertIn("cannot guarantee generalization", scores(clean))

    def test_complete_upload_and_history(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.metric)
        self.assertEqual(len(app.file_uploader), 2)
        app.file_uploader[0].upload("run.ipynb", SAMPLE).run()
        app.file_uploader[1].upload("split.csv", DATA, "text/csv").run()
        next(b for b in app.button if b.label == "Run audit").click().run()
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric], ["90.0%", "90.0%", "50.0%", "0.0%"])
        next(b for b in app.button if "trust" in b.label).click().run()
        self.assertTrue(app.chat_message)
        next(b for b in app.button if b.label == "New audit").click().run()
        self.assertFalse(app.chat_message)
        self.assertFalse(app.metric)
        app.file_uploader[0].upload("other.ipynb", SAMPLE).run()
        app.file_uploader[1].upload("other.csv", b"x,label,split\n1,a,train\n1,a,test\n", "text/csv").run()
        next(b for b in app.button if b.label == "Run audit").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 1)
        app.radio[0].set_value("History").run()
        self.assertFalse(app.exception)
        self.assertTrue(app.table)
        self.assertEqual(app.session_state["run"], 2)
        next(b for b in app.button if b.label == "Delete audit 2").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["run"], 1)
        self.assertEqual(len(app.metric), 4)

    def test_arbitrary_uploaded_headers(self):
        data = b"temperature,device type,diagnosis,cohort,model output\n21,A,healthy,train,\n22,B,fault,train,\n21,A,healthy,test,healthy\n30,C,fault,test,healthy\n"
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()
        app.file_uploader[0].upload("custom.ipynb", SAMPLE).run()
        app.file_uploader[1].upload("custom.csv", data, "text/csv").run()
        def select(label):
            return next(box for box in app.selectbox if box.label == label)
        self.assertIsNone(select("Actual label").value)
        self.assertIsNone(select("Partition (train / test)").value)
        self.assertFalse(any(button.label == "Run audit" for button in app.button))
        select("Actual label").set_value("diagnosis").run()
        select("Partition (train / test)").set_value("cohort").run()
        select("Predicted label").set_value("model output").run()
        next(b for b in app.button if b.label == "Run audit").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        report = History(Path(os.environ["MODELCLINIC_HOME"]) / "history.sqlite3").load(app.session_state["run"])
        self.assertEqual(report["inputs"], {"target": "diagnosis", "split": "cohort", "prediction": "model output"})
        self.assertEqual(report["dataset"]["feature_match_columns"], ["temperature", "device type"])
        self.assertEqual(report["dataset"]["test_rows_with_train_feature_match"], 1)
        self.assertEqual(report["dataset"]["supplied_predictions"]["accuracy"], 0.5)

    def test_reject_duplicate_header(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
        app.file_uploader[0].upload("bad.ipynb", SAMPLE).run()
        app.file_uploader[1].upload("bad.csv", b"x,label,label\n", "text/csv").run()
        self.assertTrue(app.error)
        self.assertFalse(app.metric)
