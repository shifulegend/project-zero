"""Hugging Face access for tools/catalog_gen.py: the Hub protocol, an HTTPS client that honours
429 `RateLimit` back-off and never sends the token to the CDN, and a canned-answer client for
offline tests. Stdlib only.
"""

import json
import pathlib
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from email.message import Message
from typing import IO, Any, Protocol

HF = "https://huggingface.co"
MAX_RETRIES = 5


class GenError(Exception):
    """A seed or Hub answer cannot be turned into a catalogue entry."""


class Hub(Protocol):
    """The three Hub questions the generator asks; HttpHub and FixtureHub answer them."""

    def model_info(self, repo: str) -> dict[str, Any]:
        """Model API record (sha, gated, cardData)."""

    def tree(self, repo: str, rev: str) -> list[dict[str, Any]]:
        """Root file listing of `repo` at commit `rev`."""

    def head(self, repo: str, rev: str, path: str, size: int) -> bytes:
        """The first `size` bytes of a file (fewer when the file is shorter)."""


class Opener(Protocol):
    """The part of urllib's OpenerDirector that HttpHub uses (tests substitute a fake)."""

    addheaders: list[tuple[str, str]]

    def open(self, fullurl: str, data: None = None, timeout: float | None = None) -> Any:
        """Opens `url`; the result is a context manager with read()."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Hands 3xx answers back as errors so HttpHub can follow them itself."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: Message,
        newurl: str,
    ) -> None:
        """Never builds a follow-up request."""
        return None


def as_obj(raw: bytes) -> dict[str, Any]:
    """Decodes a JSON object."""
    try:
        doc = json.loads(raw)
    except ValueError as err:
        raise GenError(f"bad JSON from the Hub: {err}") from err
    if not isinstance(doc, dict):
        raise GenError("the Hub answered with something other than a JSON object")
    return doc


def as_list(raw: bytes) -> list[dict[str, Any]]:
    """Decodes a JSON array of objects."""
    try:
        doc = json.loads(raw)
    except ValueError as err:
        raise GenError(f"bad JSON from the Hub: {err}") from err
    if not isinstance(doc, list) or not all(isinstance(e, dict) for e in doc):
        raise GenError("the Hub answered with something other than a JSON array of objects")
    return doc


def retry_wait(err: urllib.error.HTTPError, attempt: int) -> float:
    """Seconds to wait after a 429: the `RateLimit` t= value, `Retry-After`, or back-off."""
    m = re.search(r"\bt=(\d+)", err.headers.get("RateLimit", ""))
    if m:
        return float(m.group(1)) + 1
    after = err.headers.get("Retry-After", "")
    return float(after) if after.isdigit() else float(2**attempt)


class HttpHub:
    """Hub answers over HTTPS; the token goes to huggingface.co only, never to the CDN."""

    def __init__(self, token: str, sleep: Callable[[float], None] = time.sleep) -> None:
        """`token` may be empty; `sleep` is injectable for tests."""
        self.token, self.sleep = token, sleep
        self.opener: Opener = urllib.request.build_opener(NoRedirect)

    def headers(self, url: str, rng: int) -> list[tuple[str, str]]:
        """Request headers for one hop."""
        out = [("User-Agent", "project-zero-catalog-gen")]
        if rng:
            out.append(("Range", f"bytes=0-{rng - 1}"))
        if self.token and urllib.parse.urlsplit(url).hostname == "huggingface.co":
            out.append(("Authorization", f"Bearer {self.token}"))
        return out

    def hop(self, url: str, rng: int) -> tuple[bytes, str]:
        """One GET; returns (body, "") or (b"", redirect target). Retries 429 and 5xx."""
        if not url.startswith("https://"):
            raise GenError(f"refusing non-https URL {url}")
        for attempt in range(MAX_RETRIES):
            self.opener.addheaders = self.headers(url, rng)
            try:
                with self.opener.open(url, timeout=60) as resp:
                    return resp.read(rng or -1), ""
            except urllib.error.HTTPError as err:
                if err.code in (301, 302, 303, 307, 308) and err.headers.get("Location"):
                    return b"", urllib.parse.urljoin(url, err.headers["Location"])
                if err.code not in (429, 500, 502, 503, 504) or attempt == MAX_RETRIES - 1:
                    raise GenError(f"{url}: HTTP {err.code}") from err
                self.sleep(retry_wait(err, attempt))
        raise GenError(f"{url}: gave up")

    def get(self, url: str, rng: int = 0) -> bytes:
        """GETs `url` following up to 5 redirects (the Range header goes along)."""
        for _ in range(6):
            body, target = self.hop(url, rng)
            if not target:
                return body
            url = target
        raise GenError(f"{url}: too many redirects")

    def model_info(self, repo: str) -> dict[str, Any]:
        """Model API record of `repo`."""
        return as_obj(self.get(f"{HF}/api/models/{repo}"))

    def tree(self, repo: str, rev: str) -> list[dict[str, Any]]:
        """Root listing of `repo` at `rev`."""
        return as_list(self.get(f"{HF}/api/models/{repo}/tree/{rev}"))

    def head(self, repo: str, rev: str, path: str, size: int) -> bytes:
        """First `size` bytes of a file, through the CDN redirect."""
        return self.get(f"{HF}/{repo}/resolve/{rev}/{urllib.parse.quote(path)}", rng=size)


class FixtureHub:
    """Canned Hub answers read from DIR/<owner>__<repo>/{model.json,tree.json,<file>.head}."""

    def __init__(self, root: pathlib.Path) -> None:
        """`root` holds one directory per repo."""
        self.root = root

    def path(self, repo: str, name: str) -> pathlib.Path:
        """File of the fixture for `repo`."""
        return self.root / repo.replace("/", "__") / name

    def model_info(self, repo: str) -> dict[str, Any]:
        """Canned model record."""
        return as_obj(self.path(repo, "model.json").read_bytes())

    def tree(self, repo: str, rev: str) -> list[dict[str, Any]]:
        """Canned listing (the revision is ignored)."""
        return as_list(self.path(repo, "tree.json").read_bytes())

    def head(self, repo: str, rev: str, path: str, size: int) -> bytes:
        """The first `size` bytes of the canned header file."""
        return self.path(repo, path + ".head").read_bytes()[:size]
