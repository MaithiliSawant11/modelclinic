"""Verify the Groq transport, response checks and local code selection together."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from assistant import explain
from chat_format import blocks
from dashboard import build_report
from retrieval import VERSION, chunks_from_notebook
from storage import History
from verify_groq import example, verify


def completion(text):
    return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}


def reason(text):
    return completion(json.dumps({"explanation": text}))


WHY = "Learning settings from training examples alone keeps test examples separate."


class GroqTests(unittest.TestCase):
    @patch("assistant.requests.post")
    def test_realistic_four_turn_route(self, network):
        network.return_value.status_code = 200
        network.return_value.json.side_effect = [
            completion("Check the repeated inputs before trusting the score. Split first."),
            completion("Skip the artificial copies and fit scaling on training data only."),
            reason(WHY),
            completion("Split before scaling. Repeated inputs can inflate the score.")]
        self.assertTrue(verify("dummy", pause=0))
        payload = network.call_args_list[2].kwargs["json"]
        self.assertTrue(payload["response_format"]["json_schema"]["strict"])
        for term in ("train_test_split", "fit_transform", "Give me the corrected", "previous_question"):
            self.assertNotIn(term, str(payload["messages"]))

    def ask(self, results, question="Give me the corrected Python code."):
        nb, data = example()
        report = build_report(nb, data, "label", "partition", "prediction")
        with tempfile.TemporaryDirectory() as tmp, patch("assistant.search", return_value=[]), patch("assistant.requests.post") as net:
            history = History(Path(tmp) / "test.db")
            run = history.save("a", "b", report, chunks_from_notebook(nb), VERSION)
            net.return_value.status_code = 200
            net.return_value.json.side_effect = results
            return explain(report, question, history, run, "Groq", "dummy")

    def test_retry_keeps_only_checked_sample(self):
        for invalid in (reason(WHY + "\nX = X_original"), reason(WHY + "\n```python\nx = 2\n```"),
                        completion("not JSON"), reason("Cell 999 needs a training and test split.")):
            reply = self.ask([invalid, reason(WHY)])
            self.assertEqual(reply["route"], "Groq · RAG")
            self.assertIn("second response passed", reply["detail"])
            self.assertIn(WHY, reply["text"])
            self.assertNotIn("X_original", reply["text"])
            self.assertEqual(sum(k == "python" for k, _ in blocks(reply["text"])), 1)

    def test_repeated_failure_never_claims_success(self):
        reply = self.ask([reason(WHY + " Fit on all rows before splitting.")] * 2)
        self.assertIn("Offline", reply["route"])
        self.assertNotIn("Fit on all", reply["text"])
        self.assertIn("scaler.fit_transform(X_train)", reply["text"])

    def test_undefined_placeholders_in_general_answers(self):
        for question in ("What should I fix?", "Can I trust the accuracy?", "Explain my complete audit in simple words."):
            reply = self.ask([completion("Split first.\nX = X_original\ny = y_original"), completion(WHY)], question)
            self.assertNotIn("X_original", reply["text"])
            self.assertIn("second response passed", reply["detail"])
