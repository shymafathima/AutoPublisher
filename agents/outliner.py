import json
import urllib.request

from schemas.outline_schema import (
    OutlinerInput,
    OutlinerOutput,
    validate_outline_evidence
)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"

def create_outliner_prompt(outliner_input: OutlinerInput) -> str:
    research_data = outliner_input.research.model_dump(mode="json")

    research_json = json.dumps(
        research_data,
        ensure_ascii=False,
        indent=2
    )

    prompt = f"""
    You are an Outliner Agent.

    Create a structured article outline using the research provided below.

    Topic: {outliner_input.topic}

    Research Data:
    {research_json}

    
Instructions:
1. Create a suitable title.
2. Write a short introduction.
3. Organise the research into logical sections.
4. Every section must contain a heading.
5. The key_points field MUST be a JSON array of strings, not a single string.
6. Include at least two concise key points in each section.
7. The evidence_ids field MUST be a JSON array of strings.
8. Use only evidence IDs present in the research data.
9. Do not invent evidence IDs.
10. Write a suitable conclusion.

IMPORTANT JSON FORMAT:
- sections must be an array of objects.
- heading must be a string.
- key_points must be an array of strings.
- evidence_ids must be an array of strings.
- Do not replace arrays with strings.

Example section:
{{
    "heading": "Python Basics",
    "key_points": [
        "Python is a high-level programming language.",
        "Python is known for readable syntax."
    ],
    "evidence_ids": ["E1"]
}}


    Return only valid JSON with these fields:
    title, introduction, sections, conclusion.

    Each section must contain:
    heading, key_points, evidence_ids.
    """

    return prompt

def call_ollama(prompt: str) -> str:
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "format": "json"
    }

    request_data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=request_data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))

        if not isinstance(result.get("response"), str) or not result["response"].strip():
            raise ValueError("Ollama returned an empty or invalid response")

        return result["response"]

    except Exception as error:
        raise RuntimeError(
            f"Failed to communicate with Ollama: {error}"
        ) from error

def parse_outliner_response(response: str) -> OutlinerOutput:
    try:
        outline_data = json.loads(response)

        outline = OutlinerOutput.model_validate(outline_data)

        return outline

    except (json.JSONDecodeError, ValueError) as error:
        raise ValueError(
            f"Failed to parse or validate outline: {error}"
        ) from error

def run_outliner(outliner_input: OutlinerInput) -> OutlinerOutput:
    prompt = create_outliner_prompt(outliner_input)

    response = call_ollama(prompt)

    outline = parse_outliner_response(response)

    try:
        validate_outline_evidence(outline, outliner_input.research)
    except ValueError as error:
        raise ValueError(
            f"Outliner evidence validation failed: {error}"
        ) from error

    return outline