import json
import urllib.request

from schemas.writer_schema import (
    WriterInput,
    WriterOutput,
    validate_writer_evidence,
    validate_writer_outline
)
# Add the Ollama configuration
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"

# Create the Writer prompt function
def create_writer_prompt(writer_input: WriterInput) -> str:
    research_data = writer_input.research.model_dump(mode="json")
    outline_data = writer_input.outline.model_dump(mode="json")

    research_json = json.dumps(
        research_data,
        ensure_ascii=False,
        indent=2
    )

    outline_json = json.dumps(
        outline_data,
        ensure_ascii=False,
        indent=2
    )

    allowed_evidence_ids = [
        item.evidence_id
        for item in writer_input.research.evidence
    ]

    allowed_evidence_json = json.dumps(allowed_evidence_ids)

    prompt = f"""
You are a professional content writer.

Write a complete, informative article using the supplied research and outline.

TOPIC:
{writer_input.topic}

TARGET AUDIENCE:
{writer_input.target_audience}

CONTENT TYPE:
{writer_input.content_type}

WRITING TONE:
{writer_input.tone}

RESEARCH DATA:
{research_json}

APPROVED OUTLINE:
{outline_json}

ALLOWED EVIDENCE IDs:
{allowed_evidence_json}

IMPORTANT INSTRUCTIONS:
1. Follow the approved outline section headings.
2. Write meaningful paragraphs under every section.
3. Use only information supported by the supplied research.
4. Do not invent facts, statistics, quotations, or sources.
5. Use only the allowed evidence IDs.
6. Source IDs and Evidence IDs are different. Never use Source IDs as evidence IDs.
7. Assign evidence IDs only to the sections where they are listed in the approved outline.
8. Do not create additional sections.
9. Write a clear introduction and conclusion.
10. Return valid JSON only.

OUTPUT FORMAT:
{{
    "title": "Article title",
    "introduction": "Introduction text",
    "sections": [
        {{
            "heading": "Approved section heading",
            "content": "Section content",
            "evidence_ids": ["E1"]
        }}
    ],
    "conclusion": "Conclusion text"
}}
"""

    return prompt

# Create the Ollama API function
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
            response_data = json.loads(response.read().decode("utf-8"))

        generated_text = response_data.get("response", "")

        if not generated_text:
            raise ValueError("Ollama returned an empty response.")

        return generated_text

    except Exception as error:
        raise RuntimeError(
            f"Writer Agent failed to communicate with Ollama: {error}"
        ) from error

# Create the response parser:Ollama returns the generated article as JSON text. We need to convert that text into a validated WriterOutput object.
def parse_writer_response(response_text: str) -> WriterOutput:
    try:
        response_data = json.loads(response_text)

        return WriterOutput.model_validate(response_data)

    except (json.JSONDecodeError, ValueError) as error:
        raise ValueError(
            f"Writer Agent returned an invalid response: {error}"
        ) from error

# Create run_writer():connects all the smaller functions into one complete workflow.
def run_writer(writer_input: WriterInput) -> WriterOutput:
    prompt = create_writer_prompt(writer_input)

    response_text = call_ollama(prompt)

    writer_output = parse_writer_response(response_text)

    validate_writer_evidence(
        writer_output,
        writer_input.research
    )

    validate_writer_outline(
        writer_output,
        writer_input.outline
    )

    return writer_output
"""
Main function for article generation called by other parts of AutoPublisher.

Workflow:
    1. Create prompt: Prepare research, outline, and writing instructions.
    2. Call Ollama: Ask the AI model to generate the article.
    3. Parse response: Convert the JSON response into WriterOutput.
    4. Validate evidence: Reject evidence IDs that don't exist in the research.
    5. Validate outline: Reject headings and evidence assignments that don't match the outline.
    6. Return article: Return the validated article.
"""
