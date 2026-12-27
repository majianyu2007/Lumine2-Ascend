from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from lumine2_client.cli import parse_args
from lumine2_client.model.client import ModelClient, make_model_client, normalize_endpoint
from lumine2_client.model.inference import error_details


class ModelEndpointTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        dotenv = patch("lumine2_client.model.client._load_dotenv")
        environment.start()
        dotenv.start()
        self.addCleanup(environment.stop)
        self.addCleanup(dotenv.stop)

    def test_cli_accepts_root_v1_or_completion_url(self):
        for suffix in ("", "/", "/v1", "/v1/chat/completions", "/chat/completions/"):
            with self.subTest(suffix=suffix):
                root = "http://127.0.0.1:8765/model"
                expected = "/chat/completions" if suffix == "/chat/completions/" else "/v1/chat/completions"
                args = parse_args(["--model-api-url", root + suffix])
                self.assertEqual(root + expected, args.model_api_url)

    def test_override_only_applies_to_that_client(self):
        with patch.dict(os.environ, {'MODEL_API_URL':'http://127.0.0.1:8000/v1'}):
            with make_model_client(endpoint='http://[::1]:8765') as external:
                self.assertEqual('http://[::1]:8765/v1/chat/completions', external.api_url)
            with make_model_client() as default:
                self.assertEqual('http://127.0.0.1:8000/v1/chat/completions', default.api_url)

    def test_environment_uses_the_same_normalization_and_route_derivation(self):
        mount = "http://127.0.0.1:8765/mounted"
        with make_model_client() as client:
            self.assertEqual("http://localhost:8000/v1/chat/completions", client.api_url)
        with patch.dict(os.environ, {"MODEL_BASE_URL": mount + "/v1/"}):
            with make_model_client() as client:
                self.assertEqual(mount + "/v1/chat/completions", client.api_url)
            with patch.dict(os.environ, {"MODEL_API_URL": mount + "/chat/completions/"}):
                with make_model_client() as client:
                    self.assertEqual(mount + "/chat/completions", client.api_url)
                    self.assertEqual(mount + "/health", client._service_route("/health"))
                    self.assertEqual(mount + "/reset", client._service_route("/reset"))

    def test_invalid_endpoints_are_rejected(self):
        for value in ('', 'local:8765', 'file:///temp/f', 'http://host:nan', 'http://host:0',
                      'https://user@host', 'https://:password@host', 'https://host?mode=local', 'http://host#section',
                      'http://two words', 'http://host/path\\redirect', 'http://host/invalid\npath'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_endpoint(value)
        with patch.dict(os.environ, {"MODEL_API_URL": "https://:password@host/chat/completions"}):
            with self.assertRaisesRegex(ValueError, "without credentials"):
                make_model_client()

    def test_reverse_proxy_mount_and_authorized_sibling_routes(self):
        mount = 'https://example.test/proxy/v1/chat/completions/lumine'
        health = dict(reasoning=False, force_thinking_steps=-1, action_window_frames=120, max_len=131072)
        with patch.dict(os.environ, {'MODEL_API_KEY':'test-key'}), TemporaryDirectory() as directory:
            with make_model_client(endpoint=mount) as client, patch.object(client, '_request') as request:
                request.return_value.json.return_value = health
                self.assertEqual(client.check_server_config(log_path=Path(directory)/'client'), health)
                request.assert_called_once_with('get', mount+'/health',
                                                headers={'Authorization':'Bearer test-key'}, timeout=60.0)
                request.reset_mock()
                client.reset()
                request.assert_called_once_with('post', mount+'/reset',
                                                headers={'Authorization':'Bearer test-key'}, timeout=10)

    def test_plaintext_warning_requires_a_key_and_a_non_loopback_host(self):
        logger = "lumine2_client.model.client"
        for endpoint, key in (("http://127.12.0.1", "test-key"), ("http://[::1]", "test-key"),
                              ("http://[::ffff:127.0.0.1]", "test-key"), ("http://LOCALHOST.", "test-key"),
                              ("https://example.test", "test-key"), ("http://example.test", None)):
            with self.subTest(endpoint=endpoint, key=bool(key)), self.assertNoLogs(logger, level="WARNING"):
                with ModelClient(endpoint, "Lumine2", api_key=key):
                    pass
        with self.assertLogs(logger, level="WARNING") as logs:
            with ModelClient("http://example.test", "Lumine2", api_key="test-key"):
                pass
        self.assertEqual(1, len(logs.output))
        self.assertIn("unencrypted HTTP", logs.output[0])
        self.assertNotIn("test-key", logs.output[0])

    def test_no_authenticated_api_call_follows_a_redirect(self):
        source_calls, redirected_calls = [], []
        statuses = {"/mounted/health": 302, "/mounted/reset": 307, "/mounted/chat/completions": 308}

        def sink(handler):
            redirected_calls.append((handler.command, handler.path))
            handler.send_response(204)
            handler.end_headers()

        location = self.serve(sink) + "/fixture-redirect-target"

        def redirect(handler):
            source_calls.append((handler.command, handler.path, handler.headers.get("Authorization")))
            handler.send_response(statuses[handler.path])
            handler.send_header("Location", location)
            handler.end_headers()
            handler.wfile.write(b"fixture redirect body")

        origin = self.serve(redirect)
        with patch.dict(os.environ, {"MODEL_API_URL": origin + "/mounted/chat/completions", "MODEL_API_KEY": "test-key"}):
            with make_model_client() as client, TemporaryDirectory() as directory:
                client._session.trust_env = False
                for call, status in ((lambda: client.check_server_config(log_path=Path(directory) / "client"), 302),
                                     (client.reset, 307), (lambda: client.complete([]), 308)):
                    with self.subTest(status=status):
                        with self.assertRaisesRegex(RuntimeError, "Redirects are disabled") as raised:
                            call()
                        self.assertNotIn(location, str(raised.exception))
                        self.assertNotIn("fixture redirect body", str(raised.exception))
                        self.assertNotIn("test-key", str(raised.exception))
                        self.assertFalse(error_details(raised.exception, "request")["retryable"])
        self.assertEqual(source_calls, [("GET", "/mounted/health", "Bearer test-key"),
                                        ("POST", "/mounted/reset", "Bearer test-key"),
                                        ("POST", "/mounted/chat/completions", "Bearer test-key")])
        self.assertEqual([], redirected_calls)

    def serve(self, respond):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                respond(self)

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                respond(self)

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join, 2)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"


if __name__ == '__main__':
    unittest.main()
