# We'll test:
# 1. Search results contain valid URLs.
# 2. Fetcher retrieves HTML.
# 3. Extractor returns meaningful text.
# 4. Invalid or empty content is handled correctly.
# This will help us catch problems before adding Ollama.

import pytest

from agents.researcher import build_research_output
from agents.researcher import build_sources
from agents.researcher import build_evidence

from research.search import search_web
from research.fetcher import fetch_webpage
from research.extractor import extract_text


def test_search_web_returns_valid_results(monkeypatch):
    from research import search

    mock_results = [
        {
            "title": "Python Documentation",
            "href": "https://docs.python.org/",
            "body": "Official Python documentation"
        },
        {
            "title": "Python Tutorial",
            "href": "https://www.python.org/",
            "body": "Learn Python programming"
        }
    ]

    class MockDDGS:
        def text(self, query, max_results):
            return mock_results

    monkeypatch.setattr(search, "DDGS", MockDDGS)

    results = search.search_web(
        "Python programming",
        max_results=2
    )

    assert len(results) == 2
    assert results[0]["title"] == "Python Documentation"
    assert results[0]["url"] == "https://docs.python.org/"
    assert results[0]["description"] == "Official Python documentation"


def test_search_web_rejects_empty_query():
    with pytest.raises(ValueError):
        search_web("   ")


def test_fetch_webpage_downloads_html():
    html = fetch_webpage(
        "https://docs.python.org/3/tutorial/introduction.html"
    )

    assert isinstance(html, str)
    assert len(html) > 1000
    assert "Informal Introduction to Python" in html


def test_fetch_webpage_rejects_invalid_url():
    with pytest.raises(ValueError):
        fetch_webpage("invalid-url")


def test_extract_text_returns_readable_content():
    html = fetch_webpage(
        "https://docs.python.org/3/tutorial/introduction.html"
    )

    text = extract_text(html)

    assert isinstance(text, str)
    assert len(text) >= 200
    assert "Python" in text


def test_extract_text_rejects_empty_html():
    with pytest.raises(ValueError):
        extract_text("")


def test_extract_text_rejects_insufficient_content():
    html = "<html><body><p>Too short</p></body></html>"

    with pytest.raises(ValueError):
        extract_text(html)

def test_build_evidence_creates_valid_evidence():
    documents = [
        {
            "url": "https://docs.python.org/",
            "text": (
                "Python is a high-level programming language. "
                "It emphasizes code readability and simplicity."
            )
        }
    ]

    result = find_matching_sentence(
        "Python emphasizes code readability and simplicity",
        source_text
    )

    assert result is not None
    assert "readability and simplicity" in result

# Remove the two tests specifically written for find_matching_sentence().
def test_build_evidence_creates_valid_evidence():
    documents = [
        {
            "url": "https://docs.python.org/",
            "text": (
                "Python is a high-level programming language. "
                "It emphasizes code readability and simplicity."
            )
        }
    ]

    findings = [
        {
            "source_index": 0,
            "claim_or_finding": (
                "Python emphasizes code readability and simplicity"
            ),
            "excerpt": (
                "Python is a high-level programming language. "
                "It emphasizes code readability and simplicity."
            ),
            "relevance_score": 0.9
        }
    ]

    result = build_evidence(findings, documents)

    assert len(result) == 1
    assert result[0].evidence_id == "E1"
    assert result[0].source_id == "S1"
    assert "readability and simplicity" in result[0].excerpt
    assert str(result[0].supporting_url) == "https://docs.python.org/"

def test_build_sources_creates_valid_sources():
    documents = [
        {
            "title": "Python Documentation",
            "url": "https://docs.python.org/",
            "publisher": "docs.python.org",
            "retrieved_at": "2026-12-31T10:00:00+00:00"
        }
    ]

    findings = [
        {
            "source_index": 0,
            "relevance_score": 0.9
        }
    ]

    result = build_sources(documents, findings)

    assert len(result) == 1
    assert result[0].source_id == "S1"
    assert result[0].title == "Python Documentation"
    assert result[0].publisher == "docs.python.org"
    assert result[0].relevance_score == 0.9
    assert str(result[0].url) == "https://docs.python.org/"

def test_build_research_output_creates_valid_output():
    from schemas.common_schema import TopicInput

    topic_input = TopicInput(
        topic="Python Programming",
        target_audience="Beginners",
        content_type="blog",
        tone="Educational",
        keywords=["Python", "Programming"]
    )

    documents = [
        {
            "title": "Python Documentation",
            "url": "https://docs.python.org/",
            "publisher": "docs.python.org",
            "retrieved_at": "2026-12-31T10:00:00+00:00",
            "text": (
                "Python is a high-level programming language. "
                "It emphasizes code readability and simplicity."
            )
        }
    ]

    research_data = {
        "research_summary": "Python is a readable programming language.",
        "key_findings": [
            "Python emphasizes readability and simplicity."
        ],
        "findings": [
            {
                "source_index": 0,
                "claim_or_finding": (
                    "Python emphasizes code readability and simplicity"
                ),
                "excerpt": (
                    "Python is a high-level programming language. "
                    "It emphasizes code readability and simplicity."
                ),
                "relevance_score": 0.9
            }
        ],
        "keywords": ["Python", "Readability"],
        "research_gaps": ["More advanced applications need research."]
    }

    result = build_research_output(
        topic_input,
        research_data,
        documents
    )

    assert result.topic == "Python Programming"
    assert len(result.sources) == 1
    assert len(result.evidence) == 1
    assert result.sources[0].source_id == "S1"
    assert result.evidence[0].evidence_id == "E1"
    assert result.key_findings[0] == (
        "Python emphasizes readability and simplicity."
    )
    assert result.research_gaps == [
        "More advanced applications need research."
    ]
# python -m pytest tests/test_research.py -v
# These tests use real websites and the live search service, so they require an internet connection.
# If a website or search provider is temporarily unavailable, a test may fail for an external reason rather than a code defect.
# Install pytest
# Run this command in your VS Code terminal:
# python -m pip install pytest 
# Install a compatible version: 
# python -m pip install "packaging>=24,<25"
