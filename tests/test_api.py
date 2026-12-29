"""Exercise the HTTP interface without audio, model weights or a GPU."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
from threading import Event
import unittest
from unittest.mock import patch

from lrc_generator.errors import InvalidLyrics, ModelLoadError


@unittest.skipUnless(importlib.util.find_spec("fastapi"), "Run in the project Docker image")
class ApiTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        from api.main import app

        self.client = self.enterContext(TestClient(app))

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_alignment_openapi_contract(self):
        schema = self.client.get("/openapi.json").json()
        endpoint = schema["paths"]["/api/v1/alignments"]["post"]
        form = endpoint["requestBody"]["content"]["multipart/form-data"]["schema"]
        fields = schema["components"]["schemas"][form["$ref"].split("/")[-1]]
        self.assertEqual(set(fields["required"]), {"audio", "lyrics"})
        self.assertEqual(fields["properties"]["audio"]["format"], "binary")
        self.assertEqual(fields["properties"]["lyrics"]["type"], "string")
        result = endpoint["responses"]["200"]["content"]["application/json"]["schema"]
        self.assertEqual(result["type"], "array")
        row = schema["components"]["schemas"][result["items"]["$ref"].split("/")[-1]]
        self.assertEqual(set(row["required"]), {"text", "start", "end"})

    def test_docs_and_openapi(self):
        docs = self.client.get("/docs")
        self.assertEqual(docs.status_code, 200)
        self.assertIn("/openapi.json", docs.text)
        schema = self.client.get("/openapi.json")
        self.assertEqual(schema.status_code, 200)
        paths = schema.json()["paths"]
        self.assertIn("get", paths["/health"])
        responses = paths["/api/v1/alignments"]["post"]["responses"]
        for status in ("400", "413", "422", "500", "503"):
            model = responses[status]["content"]["application/json"]["schema"]
            self.assertEqual(model["$ref"], "#/components/schemas/ErrorResponse")


@unittest.skipUnless(importlib.util.find_spec("fastapi"), "Run in the project Docker image")
class AlignmentLifecycleTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        from api.main import app

        self.factory = self.enterContext(patch("api.main.LRCGenerator"))
        self.generate = self.factory.return_value.generate
        self.generate.return_value = []
        self.client = self.enterContext(TestClient(app))

    def post(self, lyrics="가"):
        return self.client.post(
            "/api/v1/alignments",
            files={"audio": ("sample.wav", b"sample", "audio/wav")},
            data={"lyrics": lyrics},
        )

    def test_multipart_response_and_cleanup(self):
        lines = "첫 줄\r\n第二行"
        expected = [
            {"text": "첫 줄", "start": 0.1, "end": 0.3},
            {"text": "第二行", "start": 0.4, "end": 0.8},
        ]

        def check(audio, *, lyrics):
            self.assertEqual(audio.read(), b"sample")
            self.assertEqual(lyrics, lines)
            return expected

        self.generate.side_effect = check
        response = self.post(lines)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected)
        self.assertTrue(self.generate.call_args.args[0].closed)

    def test_malformed_multipart_uses_error_envelope(self):
        response = self.client.post(
            "/api/v1/alignments", headers={"Content-Type": "multipart/form-data"}, content=b"broken"
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"error": {"code": "BAD_REQUEST", "message": "Bad Request"}})
        self.generate.assert_not_called()

    def test_lyrics_must_be_text_not_file(self):
        response = self.client.post(
            "/api/v1/alignments",
            files={"audio": ("sample.wav", b"sample"), "lyrics": ("lyrics.txt", b"text")},
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "INVALID_LYRICS")
        self.generate.assert_not_called()

    def test_missing_fields(self):
        for kwargs in ({"data": {"lyrics": "가"}}, {"files": {"audio": ("clip.wav", b"x")}}):
            self.assertEqual(self.client.post("/api/v1/alignments", **kwargs).status_code, 422)
        self.generate.assert_not_called()

    def test_reuses_one_generator(self):
        self.client.get("/health")
        self.generate.assert_not_called()
        for _ in range(2):
            self.assertEqual(self.post().status_code, 200)
        self.factory.assert_called_once_with()
        self.assertEqual(self.generate.call_count, 2)
        self.assertEqual(self.generate.call_args.kwargs["lyrics"], "가")

    def test_busy_rejects_overlap_but_not_health(self):
        started, release = Event(), Event()

        def hold(*args, **kwargs):
            started.set()
            if not release.wait(timeout=5):
                raise TimeoutError("First request was not released")
            return []

        self.generate.side_effect = hold
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(self.post)
            try:
                self.assertTrue(started.wait(timeout=5))
                self.assertEqual(self.client.get("/health").status_code, 200)
                busy = self.post()
                self.assertEqual(busy.status_code, 503)
                self.assertEqual(busy.json()["error"]["code"], "SERVER_BUSY")
                self.generate.assert_called_once()
            finally:
                release.set()
            self.assertEqual(first.result(timeout=5).status_code, 200)
        self.assertEqual(self.post().status_code, 200)

    def test_failure_releases_slot(self):
        self.generate.side_effect = [InvalidLyrics("invalid input"), []]
        self.assertEqual(self.post().status_code, 422)
        self.assertTrue(self.generate.call_args.args[0].closed)
        self.assertEqual(self.post().status_code, 200)

    def test_file_size_limit(self):
        with patch("api.routes.MAX_AUDIO_BYTES", 5):
            response = self.post()
            self.assertEqual(response.status_code, 413)
            self.assertEqual(response.json()["error"]["code"], "FILE_TOO_LARGE")
            self.generate.assert_not_called()
        with patch("api.routes.MAX_AUDIO_BYTES", 6):
            self.assertEqual(self.post().status_code, 200)

    def test_internal_errors_do_not_expose_details(self):
        from fastapi.testclient import TestClient

        from api.main import app

        self.generate.side_effect = ValueError("private error detail")
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post("/api/v1/alignments", files={"audio": ("x.wav", b"x")},
                                   data={"lyrics": "x"})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["error"]["code"], "INTERNAL_ERROR")
        self.assertNotIn("private", response.text)

    def test_model_unavailable(self):
        self.generate.side_effect = ModelLoadError("private error detail")
        with self.assertLogs("api.exceptions", level="ERROR"):
            response = self.post()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "MODEL_UNAVAILABLE")
        self.assertNotIn("private", response.text)


@unittest.skipUnless(importlib.util.find_spec("fastapi"), "Run in the project Docker image")
class InputErrorTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        from api.main import app

        self.client = self.enterContext(TestClient(app))
        self.load = self.enterContext(patch("lrc_generator.generator.OmniASR.load"))

    def test_invalid_inputs_do_not_load_model(self):
        import io
        import wave

        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", ""))
            audio.writeframes(bytes(6400))
        for audio, lyrics, code in [
            (b"broken", "a", "INVALID_AUDIO_FORMAT"),
            (buffer.getvalue(), "a", "INVALID_AUDIO"),
            (b"x", "   ", "INVALID_LYRICS"),
            (b"x", "a" * 50001, "INVALID_LYRICS"),
        ]:
            with self.subTest(code=code):
                response = self.client.post("/api/v1/alignments", files={"audio": ("x.wav", audio)},
                                            data={"lyrics": lyrics})
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["error"]["code"], code)
        self.load.assert_not_called()

    def test_validation_and_http_errors(self):
        response = self.client.post("/api/v1/alignments", data={"lyrics": "private lyrics"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "INVALID_AUDIO_FORMAT")
        self.assertNotIn("private", response.text)
        response = self.client.post("/health")
        self.assertEqual(response.status_code, 405)
        self.assertEqual(response.json()["error"]["code"], "METHOD_NOT_ALLOWED")
        self.assertIn("GET", response.headers["allow"])

    def test_load_failure_retries_and_distinguishes_unsupported_character(self):
        from types import SimpleNamespace

        self.load.side_effect = [ValueError("private model error"), SimpleNamespace(vocab={"a": 1})]
        with patch("lrc_generator.generator.read_audio"):
            with self.assertLogs("api.exceptions", level="ERROR"):
                first = self.client.post("/api/v1/alignments", files={"audio": ("x.wav", b"x")},
                                         data={"lyrics": "x"})
            second = self.client.post("/api/v1/alignments", files={"audio": ("x.wav", b"x")},
                                      data={"lyrics": "x"})
        self.assertEqual(first.status_code, 503)
        self.assertEqual(first.json()["error"]["code"], "MODEL_UNAVAILABLE")
        self.assertNotIn("private", first.text)
        self.assertEqual(second.status_code, 422)
        self.assertEqual(second.json()["error"]["code"], "UNSUPPORTED_CHARACTER")
        self.assertEqual(self.load.call_count, 2)
