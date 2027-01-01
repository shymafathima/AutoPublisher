# This function uses DDGS to find relevant webpages and returns structured results.
from ddgs import DDGS


def search_web(query: str, max_results: int = 5) -> list[dict]:
    """Search the web and return results with valid URLs."""

    if not query.strip():
        raise ValueError("Search query cannot be empty")

    if max_results < 1:
        raise ValueError("max_results must be at least 1")

    try:
        results = DDGS().text(
            query,
            max_results=max_results
        )

        search_results = []

        for result in results:
            url = result.get("href", "").strip()

            # Accept only complete HTTP or HTTPS URLs.
            if not url.startswith(("https://", "http://")):
                continue

            search_results.append({
                "title": result.get("title", ""),
                "url": url,
                "description": result.get("body", "")
            })

        return search_results

    except Exception as error:
        raise RuntimeError(
            f"Web search failed: {error}"
        ) from error

