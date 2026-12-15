"""
Generation-side metrics, scored by prompting your own local LLM as a judge —
no cloud API needed. These are inherently fuzzier than the retrieval metrics
(an LLM's self-rating isn't ground truth), so treat scores as directional —
good for comparing runs against each other, not as an absolute truth.

Each function asks the judge model for a single number and parses it
defensively (LLMs don't always follow format instructions perfectly).
"""
import re
import httpx


def _extract_score(text: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if not match:
        return None
    val = float(match.group(1))
    return max(0.0, min(1.0, val if val <= 1 else val / 10 if val <= 10 else val / 100))


async def _ask_judge(client: httpx.AsyncClient, ollama_url: str, model: str, prompt: str) -> str:
    resp = await client.post(
        f"{ollama_url}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=90,
    )
    resp.raise_for_status()
    return resp.json()["response"].strip()


async def faithfulness(client: httpx.AsyncClient, ollama_url: str, model: str,
                        answer: str, context: str) -> float | None:
    """Does the answer only state things supported by the retrieved context?"""
    prompt = (
        "You are a strict evaluator. Given the CONTEXT and the ANSWER below, judge whether "
        "every claim in the ANSWER is supported by the CONTEXT. Ignore style; focus only on "
        "factual grounding. Respond with ONLY a single number from 0 to 1, where 1 means fully "
        "grounded (no unsupported claims) and 0 means entirely ungrounded or contradicted.\n\n"
        f"CONTEXT:\n{context}\n\nANSWER:\n{answer}\n\nScore (0 to 1):"
    )
    response = await _ask_judge(client, ollama_url, model, prompt)
    return _extract_score(response)


async def answer_relevance(client: httpx.AsyncClient, ollama_url: str, model: str,
                            question: str, answer: str) -> float | None:
    """Does the answer actually address what was asked?"""
    prompt = (
        "You are a strict evaluator. Given the QUESTION and the ANSWER below, judge how directly "
        "and helpfully the ANSWER addresses the QUESTION, regardless of whether it's factually "
        "correct. Respond with ONLY a single number from 0 to 1, where 1 means fully relevant "
        "and on-topic, and 0 means it does not address the question at all.\n\n"
        f"QUESTION:\n{question}\n\nANSWER:\n{answer}\n\nScore (0 to 1):"
    )
    response = await _ask_judge(client, ollama_url, model, prompt)
    return _extract_score(response)


async def answer_correctness(client: httpx.AsyncClient, ollama_url: str, model: str,
                              answer: str, gold_answer: str) -> float | None:
    """Does the answer factually align with a known-correct reference answer?"""
    if not gold_answer:
        return None
    prompt = (
        "You are a strict evaluator. Given the REFERENCE ANSWER (known to be correct) and the "
        "MODEL ANSWER below, judge how factually consistent and complete the MODEL ANSWER is "
        "compared to the REFERENCE. Respond with ONLY a single number from 0 to 1, where 1 means "
        "fully correct and complete, and 0 means factually wrong or contradicts the reference.\n\n"
        f"REFERENCE ANSWER:\n{gold_answer}\n\nMODEL ANSWER:\n{answer}\n\nScore (0 to 1):"
    )
    response = await _ask_judge(client, ollama_url, model, prompt)
    return _extract_score(response)