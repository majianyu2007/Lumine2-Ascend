"""Model client for an already-running Lumine model server.

  Set MODEL_API_URL or MODEL_BASE_URL to connect to the server; there is no
  lifecycle management. Sampling (temperature, top-p) is configured on the
  server and is not sent by this client.

Configuration:
  MODEL_NAME                  model name in requests (default: Lumine2)
  MODEL_API_KEY               bearer token (optional for local servers)
  MODEL_MAX_TOKENS            default 512
  MODEL_TIMEOUT               request timeout seconds (default 60.0)

Usage:
  with make_model_client() as client:
      content = client.complete(messages)
"""

from ipaddress import IPv6Address, ip_address
import json
import logging
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import orjson
import requests

from lumine2_client.paths import CLIENT_ROOT

_DOTENV_LOADED = False

DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_MODEL    = "Lumine2"
_COMPLETION_PATH = "/chat/completions"
# The server's /health "reasoning" flag (start.sh --reasoning / --no-reasoning)
# selects the evaluation mode, and each mode has its own prompt ending in
# prompts/modes/:
#   true  -> reasoning: Adaptive Thinking with sparse reasoning history
#   false -> instant:   actions only, a plain sliding window of frames
MODES = {True: "reasoning", False: "instant"}


def make_model_client(*, endpoint=None):
    """Return a context manager that yields a ready ModelClient."""
    _load_dotenv()
    if endpoint is None:
        endpoint = _getenv("MODEL_API_URL", "MODEL_BASE_URL", default=DEFAULT_BASE_URL)
    return ModelClient(
        api_url=endpoint,
        model=_getenv("MODEL_NAME", default=DEFAULT_MODEL),
        api_key=_getenv("MODEL_API_KEY"),
        max_tokens=int(_getenv("MODEL_MAX_TOKENS", default="512")),
        timeout=float(_getenv("MODEL_TIMEOUT", default="60.0")),
    )



class ModelClient:
    """Thin OpenAI-compatible /v1/chat/completions client."""

    def __init__(self, api_url, model, api_key=None, max_tokens=512, timeout=60.0):
        self.api_url = normalize_endpoint(api_url)
        self.model = model
        self.api_key = api_key
        endpoint = urlsplit(self.api_url)
        if api_key and endpoint.scheme == "http" and not _is_loopback(endpoint.hostname):
            logging.getLogger(__name__).warning(
                "MODEL_API_KEY will be sent over unencrypted HTTP to a non-loopback host. Use HTTPS to protect it."
            )
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._session = requests.Session()
        self._session_lock = threading.Lock()
        self._active_requests = 0
        self._closing = False
        self.server_reasoning = None
        self.last_reasoning_context = None
        self.last_request_timing = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        """Close now, or let the last in-flight request close its own session."""
        with self._session_lock:
            if self._closing:
                return
            self._closing = True
            if self._active_requests == 0:
                self._session.close()

    def _request(self, method, url, **kwargs):
        # StopController may abandon its wait while requests is still blocked.
        # Never close or reuse that session until the worker has returned.
        with self._session_lock:
            if self._closing:
                raise RuntimeError("Model client is closed")
            self._active_requests += 1
        try:
            response = getattr(self._session, method)(url, allow_redirects=False, **kwargs)
            if 300 <= response.status_code < 400:
                raise requests.HTTPError(
                    f"Model API returned HTTP {response.status_code}. Redirects are disabled. Use the final endpoint URL.",
                    response=response,
                )
            return response
        finally:
            with self._session_lock:
                self._active_requests -= 1
                if self._closing and self._active_requests == 0:
                    self._session.close()

    @property
    def mode(self):
        """Evaluation mode chosen by the server, set by check_server_config()."""
        return MODES.get(self.server_reasoning)

    @property
    def reasoning_history(self):
        return self.server_reasoning is True

    def _service_route(self, suffix):
        parts = urlsplit(self.api_url)
        if not parts.path.endswith(_COMPLETION_PATH):
            raise ValueError("Model API URL must end with /chat/completions")
        mount = parts.path.removesuffix(_COMPLETION_PATH).removesuffix("/v1")
        return parts._replace(path=mount + suffix).geturl()

    def _authorization(self):
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def check_server_config(self, *, log_path):
        """Validate server-owned context policy, select the mode, and log it."""
        health_url = self._service_route("/health")
        try:
            response = self._request("get", health_url, headers=self._authorization(), timeout=self.timeout)
            response.raise_for_status()
            health = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise RuntimeError(f"Cannot read model server configuration at {health_url}: {exc}") from exc

        if not isinstance(health, dict):
            raise RuntimeError("Server /health must return a JSON object")
        reasoning = health.get("reasoning")
        if type(reasoning) is not bool:
            raise RuntimeError("Server /health must expose a boolean \"reasoning\" "
                               "(start the server with --reasoning or --no-reasoning)")
        mode = MODES[reasoning]
        required = ["reasoning", "force_thinking_steps", "action_window_frames", "max_len"]
        if reasoning:
            required.append("reasoning_history_rounds")
        missing = [key for key in required if key not in health]
        if missing:
            raise RuntimeError(f"Server /health must expose {', '.join(missing)} in {mode} mode")
        config = {key: health[key] for key in required}
        if type(config["force_thinking_steps"]) is not int:
            raise RuntimeError("Server /health must expose integer force_thinking_steps")
        if reasoning:
            rounds = config["reasoning_history_rounds"]
            if type(rounds) is not int or rounds < 0:
                raise RuntimeError("Server /health must expose reasoning_history_rounds >= 0")
        sampling_keys = ["action_temperature", "action_top_p"]
        if reasoning:
            sampling_keys = ["reasoning_temperature", "reasoning_top_p", *sampling_keys]
        for key in sampling_keys:
            if key in health:
                config[key] = health[key]
        print(f"Model server configuration ({mode} mode): "
              + json.dumps(config, ensure_ascii=False), flush=True)

        config_path = Path(str(log_path) + ".server.jsonl")
        config_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "api_url": self.api_url,
            "mode": mode,
            "reasoning": reasoning,
            "server_config": config,
        }
        with config_path.open("a", encoding="utf-8") as fout:
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.server_reasoning = reasoning
        return config

    def reset(self) -> None:
        """Call POST /reset on the server to clear KV cache and history."""
        self.last_reasoning_context = None
        self.last_request_timing = None
        reset_url = self._service_route("/reset")
        try:
            self._request("post", reset_url, headers=self._authorization(), timeout=10).raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"Server reset failed: {exc}") from exc


    def complete(self, messages: list, model=None, *, observation_index=None) -> str:
        from time import perf_counter, time as wall_time

        self.last_reasoning_context = None
        self.last_request_timing = None
        payload = {
            "model": model or self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        headers = {"Content-Type": "application/json", **self._authorization()}
        if self.reasoning_history:
            payload["include_reasoning_context"] = True
            if observation_index is not None:
                # The server keeps this field in its history, so logged
                # reasoning rounds can be matched to locally saved frames.
                payload["messages"] = [dict(message) for message in messages]
                payload["messages"][-1]["observation_index"] = observation_index
        else:
            # Instant mode: the server forces <|action_start|> and masks all
            # thought markers (action_only_v1), so replies are actions only.
            payload["action_only"] = True
        encode_started = perf_counter()
        encoded_payload = orjson.dumps(payload)
        encode_ms = (perf_counter() - encode_started) * 1000
        request_id = uuid.uuid4().hex
        headers["X-Evaluation-Request-Id"] = request_id
        try:
            timing = {
                "request_id": request_id,
                "request_bytes": len(encoded_payload),
                "request_json_encode_ms": encode_ms,
                "request_started_at_unix": wall_time(),
                "request_started_monotonic": perf_counter(),
            }
            # Publish immutable snapshots so StopController teardown never races dict mutation.
            self.last_request_timing = dict(timing)
            try:
                resp = self._request("post", self.api_url, data=encoded_payload, headers=headers, timeout=self.timeout)
            finally:
                timing.update(
                    response_received_at_unix=wall_time(),
                    response_received_monotonic=perf_counter(),
                )
                self.last_request_timing = dict(timing)
            resp.raise_for_status()
            timing["response_bytes"] = len(resp.content)
            server_timing = resp.headers.get("X-Evaluation-Timing")
            if isinstance(server_timing, str):
                try:
                    parsed_timing = orjson.loads(server_timing)
                    if isinstance(parsed_timing, dict):
                        timing["server_timing"] = parsed_timing
                except ValueError:
                    pass  # Diagnostic headers must not break inference.
            decode_started = perf_counter()
            body = orjson.loads(resp.content)
            timing["response_json_decode_ms"] = (perf_counter() - decode_started) * 1000
            self.last_request_timing = dict(timing)
        except requests.HTTPError as exc:
            status = exc.response.status_code
            if 300 <= status < 400:
                raise RuntimeError(str(exc)) from exc
            raise RuntimeError(
                f"Model API HTTP {status}: {exc.response.text[:500]}"
            ) from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"Model API request failed: {exc}") from exc

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                f"Unexpected API response: {json.dumps(body)[:500]}"
            ) from exc

        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Model API returned an empty message")
        if not self.reasoning_history:
            # Instant mode: the server owns the sliding window; nothing to track here.
            return content
        # The server returns the sparse reasoning prefix it actually used, as
        # text with image_ref placeholders; images live in the observation log.
        context = body.get("reasoning_context")
        if not isinstance(context, dict) or not isinstance(context.get("history"), list):
            raise RuntimeError("Server must return reasoning_context.history in reasoning mode")
        self.last_reasoning_context = context
        return content



def normalize_endpoint(value):
    """Accept a server root, a v1 root, or a canonical or legacy chat endpoint."""
    raw = value.strip()
    parsed = urlsplit(raw)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or any(ch in raw for ch in "?#\\")
            or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw)):
        raise ValueError("expected an HTTP or HTTPS server URL without credentials, query or fragment")
    port = parsed.port
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("server port is outside the supported range")
    path = parsed.path.rstrip("/")
    if not path.endswith(_COMPLETION_PATH):
        if not path.endswith("/v1"):
            path += "/v1"
        path += _COMPLETION_PATH
    return parsed._replace(path=path).geturl()


def _is_loopback(hostname):
    if hostname.removesuffix(".") == "localhost":
        return True
    try:
        address = ip_address(hostname)
    except ValueError:
        return False
    if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_loopback


def _getenv(*names, default=None):
    for name in names:
        v = os.environ.get(name)
        if v:
            return v
    return default


def _load_dotenv():
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    protected = set(os.environ)
    for path in _dotenv_candidates():
        _load_file(path, protected)


def _dotenv_candidates():
    return [CLIENT_ROOT / ".env", Path.cwd() / ".env"]


def _load_file(path, protected):
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, val = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        if not key or key in protected:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        os.environ[key] = val
