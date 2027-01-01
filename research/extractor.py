# This module will convert downloaded HTML into clean, readable text.
# It will:
# 1. Remove scripts, styles, navigation and other unnecessary elements.
# 2. Prefer article or main content.
# 3. Extract meaningful paragraphs.
# 4. Reject pages with insufficient content.
# 5. Return clean text for Ollama.
from bs4 import BeautifulSoup


def extract_text(html: str) -> str:
    """
    Extract meaningful readable text from webpage HTML.
    """

    if not html.strip():
        raise ValueError("HTML content cannot be empty")

    soup = BeautifulSoup(html, "html.parser")

    # Remove unnecessary webpage elements.
    for element in soup([
        "script",
        "style",
        "nav",
        "header",
        "footer",
        "aside",
        "noscript"
    ]):
        element.decompose()

    # Prefer the main article content.
    main_content = (
        soup.find("article")
        or soup.find("main")
        or soup.find("div", {"role": "main"})
        or soup.body
    )

    if main_content is None:
        raise ValueError("No webpage content found")

    # Extract meaningful paragraphs.
    paragraphs = [
        paragraph.get_text(" ", strip=True)
        for paragraph in main_content.find_all("p")
        if len(paragraph.get_text(strip=True)) > 40
    ]

    # Fall back to all readable text if no paragraphs exist.
    if paragraphs:
        extracted_text = "\n".join(paragraphs)
    else:
        extracted_text = main_content.get_text(" ", strip=True)

    if len(extracted_text) < 200:
        raise ValueError("Insufficient webpage content")

    return extracted_text[:12000]
