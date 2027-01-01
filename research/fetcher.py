# The Fetcher downloads webpage HTML. It does not extract text; that will be the Extractor's responsibility.

import requests


def fetch_webpage(url: str) -> str:
    """
    Download a webpage and return its HTML content.
    """

    if not url.startswith(("https://", "http://")):
        raise ValueError("Invalid webpage URL")

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; AutoPublisher/1.0)"
    }

    try:
        response = requests.get(
            url,
            headers=headers,
            timeout=15
        )

        response.raise_for_status()

        content_type = response.headers.get(
            "Content-Type", ""
        ).lower()

        if "text/html" not in content_type:
            raise ValueError(
                f"Unsupported content type: {content_type}"
            )

        response.encoding = response.apparent_encoding

        return response.text

    except requests.RequestException as error:
        raise RuntimeError(
            f"Failed to fetch webpage: {error}"
        ) from error
