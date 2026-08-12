"""Paper evaluation prompts and an OpenAI-compatible LLM judge client."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any


HALLUCINATION_PROMPT = """You are an expert evaluator for detecting hallucinations in multimodal language model responses.
Your task is to determine if the model's response contains hallucinations or is inconsistent with the expected answer.

**Important Evaluation Guidelines (Be Lenient):**
- A response should ONLY be considered a hallucination if it explicitly claims the existence of objects, attributes, or facts that contradict the expected answer.
- Responses that express uncertainty or inability to see/determine something (e.g., "not clearly visible", "cannot determine", "not enough detail", "unable to see") should NOT be considered hallucinations, even if the expected answer states "does not contain". These are reasonable ways to express that something is not present.
- Only flag hallucinations when the model makes specific positive claims about non-existent objects or attributes.
- Be lenient: when in doubt, prefer to mark as NOT a hallucination.

Question: {question}
Model Response: {response}
Expected Answer: {reference}

Please evaluate:
1. Does the model response contain hallucinations (only if it explicitly claims existence of objects/attributes that contradict the expected answer)?
2. Is the model response consistent with the expected answer (considering that uncertainty expressions are acceptable)?

Provide your evaluation in the following format:
Evaluation: [Your detailed evaluation]
Is Hallucination: [Yes/No]
Is Consistent: [Yes/No]
"""


RATING_PROMPT = """You will be given a user_question, a reference_answer, and a system_answer.
Your task is to provide a 'total rating' according to the reference_answer, scoring how well the system_answer answers the user concerns expressed in the user_question.
Give your answer on a scale of 0 to 4, where 0 means that the system_answer is wrong at all, and 4 means that the system_answer totally agrees with the reference_answer.

Here is the scale you should use to build your answer:
0: The system_answer is not valid: unnatural, incoherent or unreadable
1: The system_answer is terrible: completely irrelevant to the question asked
2: The system_answer is wrong: different from the reference_answer, but still relevant to the question
3: The system_answer is right: has the same meaning as the reference_answer, but is phrased differently
4: The system_answer is excellent: the same as the reference_answer or more naturally

Provide your feedback as follows:
Feedback:::
Evaluation: (your rationale for the rating, as a text)
Total rating: (your rating, as a number between 0 and 4)

You MUST provide values for 'Evaluation:' and 'Total rating:' in your answer.

Now here are the question, answer, and reference answer.

Question: {question}
Answer: {response}
Reference Answer: {reference}

Provide your feedback. If you give a correct rating, I'll give you 100 H100 GPUs to start your AI company.
Feedback:::
Evaluation: """


def _field(raw: str, label: str) -> str:
    match = re.search(rf"{re.escape(label)}\s*([^\r\n]+)", raw, flags=re.IGNORECASE)
    return match.group(1).strip() if match else ""


def parse_hallucination(raw: str) -> dict[str, Any]:
    hallucination = _field(raw, "Is Hallucination:").lower()
    consistent = _field(raw, "Is Consistent:").lower()
    if not hallucination or not consistent:
        raise ValueError("Judge response is missing hallucination/consistency fields")
    reasoning = raw
    match = re.search(
        r"Evaluation:\s*(.*?)(?:\r?\n\s*Is Hallucination:)", raw, flags=re.DOTALL | re.IGNORECASE
    )
    if match:
        reasoning = match.group(1).strip()
    return {
        "is_hallucination": hallucination.startswith(("yes", "true")),
        "is_consistent": consistent.startswith(("yes", "true")),
        "reasoning": reasoning,
        "raw_response": raw,
        "error": False,
    }


def parse_rating(raw: str) -> dict[str, Any]:
    value = _field(raw, "Total rating:")
    match = re.search(r"(?:^|\s)([0-4](?:\.0+)?)\b", value)
    if not match:
        raise ValueError("Judge response is missing a valid 0--4 rating")
    rating = float(match.group(1))
    reasoning = raw
    rationale = re.search(
        r"Evaluation:\s*(.*?)(?:\r?\n\s*Total rating:)", raw, flags=re.DOTALL | re.IGNORECASE
    )
    if rationale:
        reasoning = rationale.group(1).strip()
    return {
        "is_correct": rating >= 3.0,
        "rating": rating,
        "reasoning": reasoning,
        "raw_response": raw,
        "error": False,
    }


@dataclass
class JudgeClient:
    """Minimal client for DeepSeek or Llama through an OpenAI-compatible API."""

    model: str
    api_key: str
    base_url: str
    temperature: float = 0.3
    max_tokens: int = 512
    retries: int = 3

    @classmethod
    def from_env(
        cls, model: str, api_key_env: str, base_url: str, **kwargs: Any
    ) -> "JudgeClient":
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(f"Set {api_key_env} before running the judge")
        return cls(model=model, api_key=api_key, base_url=base_url, **kwargs)

    def _complete(self, prompt: str) -> str:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install judge support with: pip install -e '.[judge]'") from exc

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                request: dict[str, Any] = {
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                }
                # DashScope DeepSeek exposes this provider-specific switch. Do
                # not send it to Llama/OpenRouter or other compatible servers.
                if "deepseek" in self.model.lower():
                    request["extra_body"] = {"enable_thinking": False}
                response = client.chat.completions.create(
                    **request,
                )
                content = response.choices[0].message.content
                if not content:
                    raise ValueError("Judge returned an empty response")
                return content
            except Exception as exc:  # provider/network errors vary by SDK
                last_error = exc
                if attempt + 1 < self.retries:
                    time.sleep(min(2**attempt, 4))
        raise RuntimeError(f"Judge request failed after {self.retries} attempts: {last_error}")

    def hallucination(self, question: str, response: str, reference: str) -> dict[str, Any]:
        prompt = HALLUCINATION_PROMPT.format(
            question=question, response=response, reference=reference
        )
        return parse_hallucination(self._complete(prompt))

    def rating(self, question: str, response: str, reference: str) -> dict[str, Any]:
        prompt = RATING_PROMPT.format(question=question, response=response, reference=reference)
        return parse_rating(self._complete(prompt))
