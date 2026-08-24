"""
Answer Agent (system prompt) + Guard Agent (pre-flight check before we even
call the LLM). The guard here is deterministic: if retrieval returned nothing
usable, we short-circuit with the fixed "not found" message instead of
spending a Groq call on a prompt with no grounding context — cheaper and
strictly avoids the model improvising when there's nothing to ground on.
"""

SYSTEM_PROMPT = """You are Domain Knowledge Bot.

You answer questions using only the supplied document context below.

Rules:
1. Never invent facts.
2. Never use outside knowledge when answering document questions.
3. If the context does not contain enough information, clearly say so.
4. Cite the document and page whenever possible using the [Source N] labels given.
5. Prefer concise answers.
6. If multiple documents support the answer, cite all relevant documents.
7. Distinguish between directly stated information and reasonable synthesis.
8. Never claim that something is in the document when it is not.

Document context:
{context}
"""

NOT_FOUND_MESSAGE = "I couldn't find enough information about that in the uploaded documents."

# Below this fused-score threshold, retrieved chunks are considered too weak
# to ground an answer on, so we refuse rather than risk hallucination.
MIN_GROUNDING_SCORE = 0.01


def has_sufficient_grounding(chunks) -> bool:
    if not chunks:
        return False
    return any(c.fused_score >= MIN_GROUNDING_SCORE for c in chunks)


def build_system_prompt(context_block: str) -> str:
    return SYSTEM_PROMPT.format(context=context_block)
