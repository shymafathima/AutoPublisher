
import json

from schemas.common_schema import TopicInput
from agents import researcher


def test_real_researcher_pipeline_with_mocked_services(monkeypatch):
    topic_input = TopicInput(
        topic="Python Programming",
        target_audience="Beginners",
        content_type="blog",
        tone="Educational",
        keywords=["Python", "Programming"]
    )

    source_text = (
        "Python is a high-level programming language. "
        "It emphasizes code readability and simplicity."
    )

    search_results = [
        {
            "title": "Python Documentation",
            "url": "https://docs.python.org/",
            "description": "Official Python documentation"
        }
    ]

    monkeypatch.setattr(
        researcher,
        "search_web",
        lambda query, max_results: search_results
    )

    monkeypatch.setattr(
        researcher,
        "fetch_webpage",
        lambda url: "<html><body>Mock webpage</body></html>"
    )

    monkeypatch.setattr(
        researcher,
        "extract_text",
        lambda html: source_text
    )

    ollama_response = {
        "research_summary": (
            "Python is a readable programming language."
        ),
        "key_findings": [
            "Python emphasizes readability and simplicity."
        ],
        "findings": [
            {
                "source_index": 0,
                "claim_or_finding": (
                    "Python emphasizes code readability and simplicity"
                ),
                "excerpt": source_text,
                "relevance_score": 0.9
            }
        ],
        "keywords": ["Python", "Readability"],
        "research_gaps": [
            "More advanced applications need research."
        ]
    }

    monkeypatch.setattr(
        researcher,
        "call_ollama",
        lambda prompt: json.dumps(ollama_response)
    )

    result = researcher.run_researcher(topic_input)

    assert result.topic == "Python Programming"
    assert len(result.sources) == 1
    assert len(result.evidence) == 1
    assert result.sources[0].source_id == "S1"
    assert result.evidence[0].evidence_id == "E1"
    assert result.sources[0].relevance_score == 0.9
    assert result.research_summary == (
        "Python is a readable programming language."
    )
