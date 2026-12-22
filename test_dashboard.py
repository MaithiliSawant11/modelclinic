"""Verify that every answer, chart and warning belongs to the active report."""

from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from assistant import explain, check_groq_connection, scores
from storage import History
from accounts import Accounts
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

    def signed_in_app(self):
        manager = Accounts(os.environ["MODELCLINIC_HOME"])
        manager.create("Test User", "test@example.com", "test-password-123")
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()
        self.assertFalse(app.file_uploader)
        next(t for t in app.text_input if t.label == "Email").set_value("test@example.com")
        next(t for t in app.text_input if t.label == "Password").set_value("test-password-123")
        next(b for b in app.button if b.label == "Sign in").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(app.file_uploader)
        return app

    def test_account_isolation_and_persistence(self):
        manager = Accounts(os.environ["MODELCLINIC_HOME"])
        a = manager.create("Alice","alice@example.com","alice-password-123")
        b = manager.create("Bob","bob@example.com","bob-password-123")
        self.assertIsNone(manager.login("alice@example.com","wrong-password"))
        self.assertEqual(manager.login("ALICE@example.com","alice-password-123"),a)
        with self.assertRaises(ValueError):
            manager.create("Other","alice@example.com","another-password")
        manager.preferences(a,"Technical","Detailed")
        self.assertEqual(manager.profile(a)["style"],"Technical")
        self.assertNotEqual(manager.profile(b)["style"],"Technical")
        alice, bob = History(manager.history_path(a)), History(manager.history_path(b))
        run = alice.save("private notebook","private data",self.report,[],VERSION)
        alice.add_message(run,"Private question",{"text":"Private answer","refs":[],"route":"Offline","facts":""})
        self.assertFalse(bob.list_runs())
        self.assertFalse(bob.messages(run))
        with self.assertRaises(ValueError):
            bob.load(run)
        self.assertFalse(bob.read_chunks(run))
        bob.delete(run)
        self.assertEqual(History(manager.history_path(a)).messages(run)[0][0],"Private question")
        alice.delete(run)
        self.assertFalse(alice.messages(run))

    def test_signup_and_logout(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()
        app.radio[0].set_value("Create account").run()
        for label, value in [("Full name","Alice"),("Email","alice@example.com"),("Password","alice-password-123"),("Confirm password","alice-password-123")]:
            next(t for t in app.text_input if t.label == label).set_value(value)
        next(b for b in app.button if b.label == "Create account").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(app.file_uploader)
        next(b for b in app.button if b.label == "Sign out").click().run()
        self.assertFalse(app.file_uploader)
        self.assertNotIn("account_id", app.session_state)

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

    def test_plain_language_chat(self):
        reply = explain(self.report, "Can I trust the accuracy?", self.store, self.run_id)
        self.assertIn("test predictions right", reply["text"])
        self.assertIn("be careful about trusting", reply["text"])
        self.assertIn("\n\n", reply["text"])
        reply = explain(self.report, "What should I fix?", self.store, self.run_id)
        self.assertIn("split the original data first", reply["text"])
        self.assertIn("same input values", reply["text"])
        self.assertIn("Hey!", explain(self.report, "hello", self.store, self.run_id)["text"])
        self.assertIn("You're welcome", explain(self.report, "thanks", self.store, self.run_id)["text"])
        self.assertTrue(all(row["run"] == self.run_id for row in reply["refs"]))

    def test_groq_generates_fix_with_preferences_and_recent_context(self):
        preferences = {"style":"Technical", "depth":"Detailed"}
        conversation = [("Earlier question", {"text":"Earlier answer"})]
        with patch("assistant.request_model", return_value={"content":"Split first and fit scaling on training data only. [Audit]"}) as model:
            reply = explain(self.report,"What should I fix?",self.store,self.run_id,"Groq","dummy",
                            conversation=conversation,preferences=preferences)
            self.assertEqual(reply["route"],"Groq · RAG")
            self.assertIn("fit scaling on training data only", reply["text"])
            self.assertNotIn("Verified rule", reply["text"])
            payload = json.loads(model.call_args.args[0][1]["content"])
            self.assertEqual(payload["preferences"],preferences)
            self.assertEqual(payload["recent_conversation"][0]["question"],"Earlier question")
        with patch("assistant.request_model", return_value={"content":"Cell 999 is broken. Fit scaling on training data."}):
            reply = explain(self.report,"What should I fix?",self.store,self.run_id,"Groq","dummy")
            self.assertIn("Offline",reply["route"])

    def test_python_code_question_survives_timeout_and_previous_question(self):
        from chat_format import blocks
        with patch("assistant.request_model",side_effect=TimeoutError) as provider:
            result = explain(self.report, "Give me the corrected Python code.", self.store,
                             self.run_id, "Groq", "dummy", previous="What should I fix?")
        self.assertEqual(provider.call_count, 1)
        self.assertIn("timeout",result["route"])
        code = [v for kind,v in blocks(result["text"]) if kind=="python"]
        self.assertEqual(len(code), 1)
        self.assertIn("scaler.fit_transform(X_train)", code[0])
        self.assertIn("scaler.transform(X_test)", code[0])
        self.assertIn("random_state=7",code[0])
        self.assertNotIn("dummy",str(result))

    def test_complete_audit_has_scores_matches_and_notebook_check(self):
        result=explain(self.report, "Explain my complete audit in simple words.",
                       self.store,self.run_id,previous="Give me the corrected Python code.")
        self.assertIn("90.0%",result["text"])
        self.assertIn("1 of 10",result["text"])
        self.assertIn("Cell 3",result["text"])
        self.assertNotIn("Possible matches",result["text"])

    def test_one_revision_after_failed_evidence_check(self):
        with patch("assistant.request_model",side_effect=[
            {"content":"Cell 999 proves 99.7% accuracy."},
            {"content":"The score is 90%, but there is a risk of leakage."}
        ]) as model:
            result=explain(self.report,"Can I trust the accuracy?",self.store,self.run_id,"Groq","dummy")
        self.assertEqual(model.call_count,2)
        self.assertEqual(result["route"],"Groq · RAG")
        self.assertNotIn("999",str(result))
        self.assertNotIn("999",str(model.call_args.args[0]))
        self.assertIn("second response passed",result["detail"])

    def test_unsupported_result_is_never_presented_as_connection_failure(self):
        with patch("assistant.request_model",return_value={"content":"You got 98.77%."}) as model:
            result=explain(self.report,"Can I trust the accuracy?",self.store,self.run_id,"Groq","dummy")
        self.assertEqual(model.call_count,2)
        self.assertEqual(result["route"],"Groq response check · Offline")
        self.assertIn("percentage",result["detail"])
        self.assertNotIn("98.77",str(result))

    def test_split_percentage_and_training_set_phrasing(self):
        self.report["notebook"]["findings"][0]["split"]["snippet"]="train, test = train_test_split(X, test_size=0.25)"
        with patch("assistant.request_model",return_value={"content":"Split off 25% for testing and fit the scaler on the training set only."}) as model:
            result=explain(self.report,"What should I fix?",self.store,self.run_id,"Groq","dummy")
        self.assertEqual(model.call_count,1)
        self.assertEqual(result["route"],"Groq · RAG")
        self.assertIn("25%",result["text"])

    def test_model_explanation_and_local_sample(self):
        from chat_format import blocks
        with patch("assistant.request_model",return_value={"content":"The test data must stay separate while you fit the scaler on training rows."}):
            result = explain(self.report,"Give me the corrected Python code.",self.store,self.run_id,"Groq","dummy")
        self.assertEqual(result["route"],"Groq · RAG")
        self.assertEqual(sum(k=="python" for k,v in blocks(result["text"])),1)
        self.assertIn("supplied locally",result["detail"])

    def test_equal_class_recall(self):
        report = build_report(SAMPLE, b"x,y,set,guess\n0,a,train,\n1,b,train,\n2,a,test,a\n3,b,test,b\n", "y", "set", "guess")
        self.assertIn("same recall (100.0%)", scores(report))
        self.assertNotIn("hardest", scores(report))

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
                app = self.signed_in_app()
                next(x for x in app.selectbox if x.label == "Assistant mode").set_value("Groq").run()
                next(b for b in app.button if b.label == "Test Groq connection").click().run()
                self.assertTrue(app.success)
                self.assertEqual(network.call_args.kwargs["headers"]["Authorization"], "Bearer saved-test-key")
                next(c for c in app.checkbox if c.label == "Use a different API key").check().run()
                next(t for t in app.text_input if t.label == "Groq API key").set_value("override-key").run()
                next(b for b in app.button if b.label == "Test Groq connection").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(network.call_args.kwargs["headers"]["Authorization"], "Bearer override-key")

    def test_accuracy_trust_uses_audit_evidence(self):
        self.assertIn("be careful about trusting this score", scores(self.report))
        clean = build_report(SAMPLE, b"x,y,set,guess\n0,a,train,\n1,b,train,\n2,a,test,a\n3,b,test,b\n", "y", "set", "guess")
        clean["notebook"]["findings"] = []
        self.assertIn("can't guarantee the model will work well on new data", scores(clean))

    def test_complete_upload_and_history(self):
        app = self.signed_in_app()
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
        next(x for x in app.radio if x.label == "Workspace").set_value("History").run()
        self.assertFalse(app.exception)
        self.assertTrue(app.table)
        self.assertEqual(app.session_state["run"], 2)
        next(b for b in app.button if b.label == "Delete audit 2").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["run"], 1)
        self.assertEqual(len(app.metric), 4)

    def test_arbitrary_uploaded_headers(self):
        data = b"temperature,device type,diagnosis,cohort,model output\n21,A,healthy,train,\n22,B,fault,train,\n21,A,healthy,test,healthy\n30,C,fault,test,healthy\n"
        app = self.signed_in_app()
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
        report = History(Accounts(os.environ["MODELCLINIC_HOME"]).history_path(app.session_state["account_id"])).load(app.session_state["run"])
        self.assertEqual(report["inputs"], {"target": "diagnosis", "split": "cohort", "prediction": "model output"})
        self.assertEqual(report["dataset"]["feature_match_columns"], ["temperature", "device type"])
        self.assertEqual(report["dataset"]["test_rows_with_train_feature_match"], 1)
        self.assertEqual(report["dataset"]["supplied_predictions"]["accuracy"], 0.5)

    def test_reject_duplicate_header(self):
        app = self.signed_in_app()
        app.file_uploader[0].upload("bad.ipynb", SAMPLE).run()
        app.file_uploader[1].upload("bad.csv", b"x,label,label\n", "text/csv").run()
        self.assertTrue(app.error)
        self.assertFalse(app.metric)
