"""Hosted consent, provider fallback, and per-account quota regression tests."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from streamlit.testing.v1 import AppTest
from assistant import explain
from dashboard import build_report
from hosted import CloudAccounts, CloudHistory, SessionExpired

ROOT = Path(__file__).parent
REPORT = build_report((ROOT / "examples/fit_before_split.ipynb").read_bytes(),
                      (ROOT / "examples/synthetic_events.csv").read_bytes(),
                      "success", "partition", "prediction")
ROW = {"id":7, "created":"2026-12-23T10:00:00+00:00", "notebook":"test", "dataset":"events"}
KEY = "unit-test-server-only-value"


class SharedAITests(TestCase):
    def setUp(self):
        self.store = Mock()
        self.store.read_chunks.return_value = []
        task = patch("assistant.search", return_value=[])
        task.start()
        self.addCleanup(task.stop)

    def ask(self, reserve, question="Can I trust the accuracy?"):
        return explain(REPORT, question, self.store, 7, "Groq", KEY, reserve_question=reserve)

    @patch("assistant.request_model")
    def test_limit_and_failure_block_routing_and_completion(self, send):
        for left in (-1, None):
            for question in ("Can I trust the accuracy?", "Tell me more please", "Give me the corrected Python code."):
                answer = self.ask(Mock(return_value=left), question)
                self.assertIn("Offline", answer["route"])
                self.assertNotIn(KEY, str(answer))
                if "Python" in question:
                    self.assertIn("fit_transform(X_train)", answer["text"])
        send.assert_not_called()

    @patch("assistant.request_model")
    def test_no_charge_for_greetings_or_offline(self, send):
        reserve = Mock()
        self.ask(reserve, "Hi")
        self.ask(reserve, "Thanks")
        explain(REPORT, "What should I fix?", self.store, 7, reserve_question=reserve)
        reserve.assert_not_called()
        send.assert_not_called()

    @patch("assistant.request_model")
    def test_last_question_includes_revision_and_tool(self, send):
        reserve = Mock(return_value=0)
        send.side_effect = [{"tool_calls":[{"function":{"name":"scores"}}]},
                            {"content":"99.87%."}, {"content":"Check the split before trusting this score."}]
        result = self.ask(reserve, "Tell me more please")
        self.assertEqual(result["route"], "Groq · RAG")
        reserve.assert_called_once_with()
        self.assertEqual(send.call_count, 3)

    @patch("assistant.request_model")
    def test_shared_limit_has_no_extra_request(self, send):
        for question in ("Tell me more please", "What should I fix?"):
            send.reset_mock()
            send.side_effect = HTTPError("https://example.com", 429, "rate limited", {}, None)
            result = self.ask(Mock(return_value=8), question)
            self.assertIn("429", result["route"])
            self.assertIn("Offline", result["route"])
            send.assert_called_once()

    def test_authenticated_counter_rejects_invalid_results(self):
        manager = Mock(spec=CloudAccounts)
        manager.profile.return_value = {"id":"alice"}
        store = CloudHistory(manager, "alice")
        for invalid in (True, "3", 11, -2, None, {}):
            manager._send.return_value = invalid
            self.assertIsNone(store.ai_quota(consume=True))
        manager._send.assert_called_with("POST", "/rest/v1/rpc/mc_ai_quota", data={"consume":True})
        manager._send.side_effect = ValueError("unavailable")
        self.assertIsNone(store.ai_quota())
        manager._send.side_effect = SessionExpired("sign in")
        with self.assertRaises(SessionExpired):
            store.ai_quota(consume=True)

    def open_audit(self, key):
        app = AppTest.from_file(str(ROOT / "cloud_app.py"), default_timeout=30)
        if key:
            app.secrets["GROQ_API_KEY"] = key
        app.run()
        self.assertFalse(app.exception)
        self.assertFalse(app.toggle)
        manager = app.session_state.cloud
        manager.session = {"user":{"id":"alice", "email":"test@example.com"}, "expiry":4102444800}
        app.session_state.account_id = "alice"
        app.session_state.run = 7
        app.run()
        self.assertFalse(app.exception)
        self.assertFalse(any("key" in item.label.lower() for item in app.text_input))
        self.assertFalse(any("Test Groq" in item.label for item in app.button))
        self.assertFalse(any("Assistant mode" in item.label for item in app.selectbox))
        return app

    @patch.object(CloudHistory,"list_runs",return_value=[ROW])
    @patch.object(CloudHistory,"load",return_value=REPORT)
    @patch.object(CloudHistory,"messages",return_value=[])
    @patch.object(CloudHistory,"read_chunks",return_value=[])
    @patch.object(CloudHistory,"add_message")
    @patch.object(CloudHistory,"ai_quota",return_value=9)
    @patch("assistant.requests.post")
    def test_live_ui_consent_and_credential_boundary(self, post, quota, save, *_):
        def ask(app):
            next(b for b in app.button if "trust" in b.label).click().run()
            self.assertFalse(app.exception)
        app = self.open_audit("")
        self.assertFalse(app.toggle)
        ask(app)
        app = self.open_audit(KEY)
        self.assertFalse(app.toggle[0].value)
        ask(app)
        quota.assert_not_called()
        post.assert_not_called()
        post.return_value.status_code = 200
        post.return_value.json.return_value = {"choices":[{"message":{"content":"Review the split first."}}]}
        app.toggle[0].set_value(True).run()
        ask(app)
        self.assertEqual(save.call_args.args[2]["route"],"Groq · RAG")
        self.assertTrue(any(x.kwargs.get("consume") for x in quota.call_args_list))
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"],"Bearer " + KEY)
        self.assertNotIn(KEY,str(post.call_args.kwargs["json"]))
        self.assertNotIn(KEY,str(save.call_args_list))
        self.assertNotIn(KEY,str(app.session_state.to_dict()))
        self.assertNotIn(KEY,str(app.caption))
        quota.return_value = -1
        ask(app)
        self.assertIn("Offline", save.call_args.args[2]["route"])
        app.toggle[0].set_value(False).run()
        ask(app)
        post.assert_called_once()
