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

    allowed_evidence_ids = [
        item.evidence_id
        for item in outliner_input.research.evidence
    ]
    allowed_evidence_json = json.dumps(allowed_evidence_ids)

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
8. Use only the evidence IDs listed in the allowed evidence IDs section below.
9. Source IDs and Evidence IDs are different.
10. Source IDs identify original sources, such as S1 and S2.
11. Evidence IDs identify specific findings, such as E1 and E2.
12. NEVER use a Source ID in the evidence_ids field.
13. The only allowed evidence IDs are:
    {allowed_evidence_json}
14. Use only these allowed evidence IDs.
15. Do not invent evidence IDs.
16. If no evidence IDs are available, use an empty array.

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


        VERY IMPORTANT OUTPUT REQUIREMENTS:

    1. You MUST return all four top-level fields:
       title, introduction, sections, conclusion.

    2. NEVER omit the conclusion field.
    3. The conclusion must be a non-empty string.
    4. The introduction must be a non-empty string.
    5. The sections array must contain at least one section.
    6. Every section must contain heading, key_points and evidence_ids.

    Return ONLY valid JSON.
    Do not include Markdown code fences.
    Do not include explanations before or after the JSON.

    REQUIRED JSON STRUCTURE:
    {{
        "title": "Learning Python",
        "introduction": "An introduction to Python programming.",
        "sections": [
            {{
                "heading": "Python Basics",
                "key_points": [
                    "Python is a high-level programming language.",
                    "Python has readable syntax."
                ],
                "evidence_ids": ["E1"]
            }}
        ],
        "conclusion": "Python is a useful programming language for beginners."
    }}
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