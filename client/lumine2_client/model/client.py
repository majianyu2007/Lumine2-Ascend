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

import json
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path

import orjson
import requests

from lumine2_client.paths import CLIENT_ROOT

_DOTENV_LOADED = False

DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_MODEL    = "Lumine2"
# The server's /health "reasoning" flag (start.sh --reasoning / --no-reasoning)
# selects the evaluation mode, and each mode has its own prompt ending in
# prompts/modes/:
#   true  -> reasoning: Adaptive Thinking with sparse reasoning history
#   false -> instant:   actions only, a plain sliding window of frames
MODES = {True: "reasoning", False: "instant"}


def make_model_client():
    """Return a context manager that yields a ready ModelClient."""
    _load_dotenv()
    return ModelClient(
        api_url=_resolve_api_url(),
        model=_getenv("MODEL_NAME", default=DEFAULT_MODEL),
        api_key=_getenv("MODEL_API_KEY"),
        max_tokens=int(_getenv("MODEL_MAX_TOKENS", default="512")),
        timeout=float(_getenv("MODEL_TIMEOUT", default="60.0")),
    )



class ModelClient:
    """Thin OpenAI-compatible /v1/chat/completions client."""

    def __init__(self, api_url, model, api_key=None, max_tokens=512, timeout=60.0):
        self.api_url = api_url
        self.model = model
        self.api_key = api_key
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
            return getattr(self._session, method)(url, **kwargs)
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

    def check_server_config(self, *, log_path):
        """Validate server-owned context policy, select the mode, and log it."""
        health_url = self.api_url.replace("/v1/chat/completions", "/health")
        try:
            response = self._request("get", health_url, timeout=self.timeout)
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
        reset_url = self.api_url.replace("/v1/chat/completions", "/reset")
        try:
            self._request("post", reset_url, timeout=10).raise_for_status()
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
        headers = {"Content-Type": "application/json"}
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
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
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
            raise RuntimeError(
                f"Model API HTTP {exc.response.status_code}: {exc.response.text[:500]}"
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



def _resolve_api_url():
    url = _getenv("MODEL_API_URL")
    if url:
        url = url.rstrip("/")
        if url.endswith("/chat/completions"):
            return url
        if url.endswith("/v1"):
            return url + "/chat/completions"
        return url + "/v1/chat/completions"
    base = _getenv("MODEL_BASE_URL", default=DEFAULT_BASE_URL).rstrip("/")
    if base.endswith("/v1/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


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
