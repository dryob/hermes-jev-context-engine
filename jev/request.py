"""Port of fast-jev-compaction's ``src/request.ts`` and ``src/client.ts``:
build/parse the Jev System One HTTP request, and the stdlib-only client.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Mapping, Optional
from urllib import error as url_error
from urllib import request as url_request

from ._types import (
    JevAsker,
    JevQuestions,
    JevResponse,
    JevState,
)

logger = logging.getLogger(__name__)


SYSTEM_ONE_URL = "https://api.typesafe.ai/v1/systemone"
DEFAULT_MODEL = "jev-latest"


def build_jev_request(
    params: Mapping[str, Any],
    state: JevState,
    questions: JevQuestions,
) -> Dict[str, Any]:
    """Build the HTTP request dict (URL, headers, body) for one Jev call."""
    return {
        "url": params.get("base_url") or SYSTEM_ONE_URL,
        "method": "POST",
        "headers": {
            "authorization": f"Bearer {params['api_key']}",
            "content-type": "application/json",
        },
        "body": json.dumps(
            {
                "model": params.get("model") or DEFAULT_MODEL,
                "state": _to_jsonable(state),
                "questions": _to_jsonable(questions),
            },
            ensure_ascii=False,
        ),
    }


# Lazy import so this module stays importable without the state helper.
from .state import _to_jsonable  # noqa: E402


def parse_jev_response(status: int, ok: bool, text: str) -> JevResponse:
    """Validate a Jev response body; raise on anything but an ``answers`` object."""
    if not ok:
        raise ValueError(f"Jev request failed ({status}): {text[:200]}")
    try:
        parsed = json.loads(text)
    except ValueError as exc:
        raise ValueError("Jev returned malformed JSON") from exc
    if not isinstance(parsed, dict) or not isinstance(parsed.get("answers"), dict):
        raise ValueError("Jev response is missing answers")
    return JevResponse(
        model=parsed.get("model"),
        answers=parsed["answers"],
        usage=parsed.get("usage"),
    )


class JevHttpClient(JevAsker):
    """Asks Jev over HTTP using only the Python stdlib.

    API key is read from ``api_key`` arg, ``params['api_key']``, or the
    ``TYPESAFE_API_KEY`` environment variable (in that order). The key is
    never logged, written to a file, or returned.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_seconds: float = 60.0,
        opener: Optional[Any] = None,
    ) -> None:
        self._api_key = api_key or os.environ.get("TYPESAFE_API_KEY") or ""
        self._model = model
        self._base_url = base_url
        self._timeout = timeout_seconds
        self._opener = opener  # injectable for tests; defaults to urlrequest

    @property
    def has_api_key(self) -> bool:
        return bool(self._api_key)

    def ask(self, state: JevState, questions: JevQuestions) -> JevResponse:
        if not self._api_key:
            raise RuntimeError("TYPESAFE_API_KEY is not configured")
        request = build_jev_request(
            {"api_key": self._api_key, "model": self._model, "base_url": self._base_url},
            state,
            questions,
        )
        req = url_request.Request(
            request["url"],
            data=request["body"].encode("utf-8"),
            headers=request["headers"],
            method=request["method"],
        )
        opener = self._opener or url_request.urlopen
        try:
            with opener(req, timeout=self._timeout) as resp:  # type: ignore[arg-type]
                status = getattr(resp, "status", None) or resp.getcode()
                text = resp.read().decode("utf-8", errors="replace")
                ok = 200 <= int(status) < 300
                return parse_jev_response(int(status), ok, text)
        except url_error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001 — body read best-effort
                pass
            raise ValueError(
                f"Jev request failed ({exc.code}): {body[:200]}"
            ) from exc
        except url_error.URLError as exc:
            raise ValueError(f"Jev request failed: {exc.reason}") from exc
