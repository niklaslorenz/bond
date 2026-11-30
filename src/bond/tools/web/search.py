import os
import re
from typing import Any, Protocol

import requests

from bond.tools.tool import FunctionParameter, ToolCallContext, tool
from bond.tools.web.util import REQUEST_TIMEOUT, TIME_RANGES, obj_to_json


@tool(
    name="web_search",
    description=(
        "Search the web for current or external information. Returns titles, URLs and "
        "short snippets only - snippets are often not enough to answer, so call "
        "fetch_page on the most promising URLs to read them. Use short, specific "
        "keyword queries (3-8 words), not full sentences. If results are poor, "
        "rephrase with different terms rather than repeating the same query. "
        "Use separate searches for separate sub-questions."
    ),
    parameters={
        "query": FunctionParameter(type="string", description="Search keywords."),
        "max_results": FunctionParameter(
            type="integer",
            description="1-10, default 5.",
        ),
        "time_range": FunctionParameter(
            type="string",
            description=f"Only return recent results. Omit unless recency matters. Allowed values are {list(TIME_RANGES.keys())}",
        ),
        "site": FunctionParameter(
            type="string", description="Restrict to a domain, e.g. 'docs.python.org'."
        ),
    },
    required=["query"],
)
def web_search(
    _: ToolCallContext,
    query: str,
    max_results: int = 5,
    time_range: str | None = None,
    site: str | None = None,
) -> str:
    """Search the web. Returns JSON: {"query", "backend", "results": [{title, url, snippet}]}."""
    try:
        query = (query or "").strip()
        if not query:
            return obj_to_json({"error": "Empty query."})
        if time_range and time_range not in TIME_RANGES:
            return obj_to_json(
                {"error": f"time_range must be one of {list(TIME_RANGES)} or omitted."}
            )
        if site:
            query = f"{query} site:{site.strip()}"
        n = max(1, min(max_results, 10))

        name, fn = _pick_backend()
        results = fn(query, n, time_range)

        # de-duplicate by URL, drop empties, trim snippets
        seen, clean = set(), []
        for r in results:
            url = r["url"].split("#")[0]
            if not url or url in seen:
                continue
            seen.add(url)
            r["url"] = url
            r["snippet"] = re.sub(r"\s+", " ", r["snippet"]).strip()[:500]
            clean.append(r)

        if not clean:
            return obj_to_json(
                {
                    "query": query,
                    "backend": name,
                    "results": [],
                    "hint": "No results. Try fewer or different keywords, or drop filters.",
                }
            )
        return obj_to_json({"query": query, "backend": name, "results": clean})
    except Exception as e:
        return obj_to_json({"error": f"Search failed: {type(e).__name__}: {e}"})


# --------------------------------------------------------------------------
# Search backends
# --------------------------------------------------------------------------


class SearchBackend(Protocol):
    def __call__(
        self, query: str, n: int, time_range: str | None
    ) -> list[dict[str, Any]]: ...


def _search_tavily(query: str, n: int, time_range: str | None) -> list[dict[str, Any]]:
    payload = {"query": query, "max_results": n, "search_depth": "basic"}
    if time_range:
        payload["time_range"] = time_range
    r = requests.post(
        "https://api.tavily.com/search",
        json=payload,
        headers={"Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"},
        timeout=REQUEST_TIMEOUT,
    )
    r.raise_for_status()
    return [
        {
            "title": x.get("title", ""),
            "url": x.get("url", ""),
            "snippet": x.get("content", ""),
        }
        for x in r.json().get("results", [])
    ]


def _search_brave(query: str, n: int, time_range: str | None) -> list[dict[str, Any]]:
    params = {"q": query, "count": n}
    if time_range:
        params["freshness"] = "p" + TIME_RANGES[time_range]
    r = requests.get(
        "https://api.search.brave.com/res/v1/web/search",
        params=params,
        headers={
            "X-Subscription-Token": os.environ["BRAVE_API_KEY"],
            "Accept": "application/json",
        },
        timeout=REQUEST_TIMEOUT,
    )
    r.raise_for_status()
    return [
        {
            "title": x.get("title", ""),
            "url": x.get("url", ""),
            "snippet": re.sub(r"<[^>]+>", "", x.get("description", "")),
        }
        for x in r.json().get("web", {}).get("results", [])
    ]


def _search_ddg(query: str, n: int, time_range: str | None) -> list[dict[str, Any]]:
    try:
        from ddgs import DDGS
    except ImportError:  # older package name
        from duckduckgo_search import DDGS  # pyright: ignore[reportMissingImports]
    kwargs: dict[str, Any] = {"max_results": n}
    if time_range:
        kwargs["timelimit"] = TIME_RANGES[time_range]
    results = DDGS().text(query, **kwargs)
    return [
        {
            "title": x.get("title", ""),
            "url": x.get("href", ""),
            "snippet": x.get("body", ""),
        }
        for x in results
    ]


def _pick_backend() -> tuple[str, SearchBackend]:
    if os.environ.get("TAVILY_API_KEY"):
        return "tavily", _search_tavily
    if os.environ.get("BRAVE_API_KEY"):
        return "brave", _search_brave
    return "duckduckgo", _search_ddg
