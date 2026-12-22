"""Exercise hosted sign-in, isolation, text search and credential boundaries."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest
import numpy as np
from hosted import CloudAccounts, CloudHistory, SessionExpired


def response(value, status=200):
    r = Mock(status_code=status, content=b"body" if value is not None else b"")
    r.json.return_value = value
    return r


SESSION = {"user":{"id":"alice", "email":"test@example.com", "user_metadata":{"name":"Alice"}},
           "access_token":"session-a", "refresh_token":"refresh-a", "expires_in":3600}


class HostedTests(TestCase):
    def client(self):
        return CloudAccounts("https://example.supabase.co", "sb_publishable_test")

    @patch("hosted.requests.request")
    def test_sign_in_logout(self, request):
        request.side_effect = [response(dict(SESSION)), response([]), response(None,204)]
        app = AppTest.from_file(str(Path(__file__).parent / "cloud_app.py"), default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.file_uploader)
        for label, value in (("Email","test@example.com"), ("Password","test-password-123")):
            next(t for t in app.text_input if t.label == label).set_value(value)
        next(b for b in app.button if b.label == "Sign in").click().run()
        self.assertTrue(app.file_uploader)
        self.assertFalse(app.exception)
        self.assertEqual(request.call_args.kwargs["params"]["owner_id"], "eq.alice")
        next(b for b in app.button if b.label == "Sign out").click().run()
        self.assertNotIn("account_id", app.session_state)
        self.assertFalse(app.file_uploader)
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state.cloud.session)

    @patch("hosted.requests.request")
    def test_storage(self, request):
        client = self.client()
        request.return_value = response(SESSION)
        uid = client.login("alice@example.com", "password")
        store = CloudHistory(client, uid)
        with self.assertRaises(SessionExpired):
            CloudHistory(client,"bob")
        vector = np.asarray([0.1, 0.4], dtype=np.float32)
        chunks = [{"vector":vector.tobytes(), "scores":vector.tobytes(), "source":"scaler.fit(X_train)", "cell":5, "line":1}]
        request.return_value = response([{"id":42}])
        run = store.save("n", "d", {}, chunks, "v1")
        saved = request.call_args.kwargs["json"]
        self.assertNotIn("owner_id",saved)
        self.assertEqual(run,42)
        request.return_value = response([saved])
        np.testing.assert_equal(store.read_chunks(run)[0]["vector"],vector)
        self.assertIn(1, store.keywords(run,"scaler"))
        self.assertEqual(request.call_args.kwargs["headers"]["Authorization"],"Bearer session-a")
        self.assertFalse(request.call_args.kwargs["allow_redirects"])
        store.delete(run)
        self.assertEqual(request.call_args.kwargs["params"],{"owner_id":"eq.alice","id":"eq.42"})
        client.sign_out()
        with self.assertRaises(SessionExpired):
            store.read_chunks(run)

    @patch("hosted.requests.request")
    def test_signup_does_not_log_in_until_confirmed(self, request):
        client = self.client()
        request.return_value = response({"id":"pending"})
        self.assertIsNone(client.create("Test","test@example.com","password-1234"))
        self.assertIsNone(client.profile("pending"))
        self.assertNotIn("Authorization", request.call_args.kwargs["headers"])
        with self.assertRaises(ValueError):
            CloudAccounts("https://example.supabase.co","sb_secret_private")

    @patch("hosted.requests.request")
    def test_expiration_does_not_switch_owner(self, request):
        client = self.client()
        request.side_effect = [response(dict(SESSION, expires_in=0)), response(dict(SESSION, user={"id":"bob"}))]
        uid = client.login("test@example.com", "pw")
        with self.assertRaises(SessionExpired):
            client.profile(uid)
