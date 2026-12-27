"""Standard library client for OpenAI-compatible Chat Completions endpoints."""

import json
import urllib.error
import urllib.request

DEFAULT_URL = "https://api.openai.com/v1"


class ModelResponseError(OSError):
    """The provider returned an unreadable chat completion."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Block redirects to avoid forwarding the API key to another endpoint."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class OpenAIModel:
    def __init__(self, api_key: str, model: str, base_url: str | None = None, timeout: float = 20.0):
        self._url = (base_url or DEFAULT_URL).rstrip("/") + "/chat/completions"
        self._api_key = api_key
        self._model = model
        self._timeout = timeout
        self._opener = urllib.request.build_opener(_NoRedirect)
        self.calls: list[str] = []
        self.errors: list[str] = []

    def complete(self, text: str) -> str:
        self.calls.append(text)
        try:
            return self._post(text)
        except Exception as error:
            # report the first failure to the CLI even if the retry succeeds
            self.errors.append(f"{type(error).__name__}: {error}")
            raise

    def _post(self, text: str) -> str:
        body = {"model": self._model, "messages": [{"role": "user", "content": text}]}
        request = urllib.request.Request(
            self._url,
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
        )
        with self._opener.open(request, timeout=self._timeout) as response:
            try:
                payload = json.load(response)
                content = payload["choices"][0]["message"]["content"]
            except (ValueError, KeyError, IndexError, TypeError, RecursionError) as error:
                raise ModelResponseError("Invalid chat completion response") from error
        if not isinstance(content, str):
            raise ModelResponseError("Expected text in the chat completion")
        return content
