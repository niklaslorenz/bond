import ipaddress
import re
import socket
from urllib.parse import urljoin, urlparse

import requests

from bond.tools.tool import FunctionParameter, ToolCallContext, tool
from bond.tools.web.util import (
    MAX_DOWNLOAD_BYTES,
    MAX_REDIRECTS,
    REQUEST_TIMEOUT,
    USER_AGENT,
    obj_to_json,
)


@tool(
    name="fetch_page",
    description=(
        "Download a web page (HTML or PDF) and return its main text. Use after "
        "web_search to read a source in full before relying on it. Long pages are "
        "paginated: if 'truncated' is true, call again with start set to the previous "
        "'end' value."
    ),
    parameters={
        "url": FunctionParameter(type="string", description="Absolute http(s) URL."),
        "max_chars": FunctionParameter(
            type="integer",
            description="500-30000, default 8000.",
        ),
        "start": FunctionParameter(
            type="integer",
            description="Character offset to resume from.",
        ),
    },
    required=["url"],
)
def fetch_page(
    _: ToolCallContext, url: str, max_chars: int = 8000, start: int = 0
) -> str:
    """Fetch a web page and return its readable text.

    Returns JSON: {url, title, text, start, end, total_chars, truncated}.
    If truncated is true, call again with start=end to read the next part.
    """
    try:
        max_chars = max(500, min(int(max_chars), 30000))
        start = max(0, int(start))
        body, ctype, final_url = _download(url)

        if "pdf" in ctype:
            try:
                import io

                from pypdf import PdfReader

                reader = PdfReader(io.BytesIO(body))
                title, text = "", "\n\n".join(
                    (p.extract_text() or "") for p in reader.pages
                )
            except ImportError:
                return obj_to_json(
                    {"error": "PDF content; install `pypdf` to read PDFs."}
                )
        elif "html" in ctype or "text" in ctype or "xml" in ctype or not ctype:
            html = body.decode("utf-8", errors="replace")
            title, text = _extract_text(html, final_url)
        else:
            return obj_to_json({"error": f"Unsupported content type: {ctype}"})

        total = len(text)
        chunk = text[start : start + max_chars]
        end = start + len(chunk)
        return obj_to_json(
            {
                "url": final_url,
                "title": title,
                "text": chunk,
                "start": start,
                "end": end,
                "total_chars": total,
                "truncated": end < total,
            }
        )
    except Exception as e:  # noqa: BLE001
        return obj_to_json({"error": f"Fetch failed: {type(e).__name__}: {e}"})


def _is_public_host(hostname: str) -> bool:
    """Block localhost / private / link-local targets (SSRF protection)."""
    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            return False
    return True


def _download(url: str) -> tuple[bytes, str, str]:
    """GET with manual redirect handling so every hop is SSRF-checked."""
    for _ in range(MAX_REDIRECTS + 1):
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("Only absolute http(s) URLs are allowed.")
        if not _is_public_host(parsed.hostname):
            raise ValueError("Blocked: URL does not resolve to a public address.")
        r = requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT,
            stream=True,
            allow_redirects=False,
        )
        if r.is_redirect or r.status_code in (301, 302, 303, 307, 308):
            url = urljoin(url, r.headers.get("Location", ""))
            r.close()
            continue
        r.raise_for_status()
        ctype = r.headers.get("Content-Type", "").lower()
        chunks, size = [], 0
        for chunk in r.iter_content(65536):
            size += len(chunk)
            chunks.append(chunk)
            if size >= MAX_DOWNLOAD_BYTES:
                break
        r.close()
        return b"".join(chunks), ctype, url
    raise ValueError("Too many redirects.")


def _extract_text(html: str, url: str) -> tuple[str, str]:
    """Return (title, main text). Best available extractor wins."""
    title = ""
    m = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
    if m:
        title = re.sub(r"\s+", " ", m.group(1)).strip()

    try:
        import trafilatura

        text = trafilatura.extract(
            html, url=url, include_links=False, include_tables=True, favor_recall=True
        )
        if text and len(text) > 200:
            return title, text
    except ImportError:
        pass

    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(
            ["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]
        ):
            tag.decompose()
        root = soup.find("main") or soup.find("article") or soup.body or soup
        text = root.get_text("\n")
    except ImportError:
        text = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", html)
        text = re.sub(r"(?s)<[^>]+>", "\n", text)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    return title, text
