"""Prompt contracts for the benchmark (Phase 5, row 7): the course contract and three variants.

A variant sets the prompt template, the strict-retry suffix, how the answer is taken from the model output, and how
abstentions are recognized. Only `abstention_fix` changes the trust gate; the others change what the model is asked to do.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

from src.query import PROMPT_TEMPLATE, STRICT_PROMPT_SUFFIX, contains_abstention_line, is_abstention, normalize_abstention_line

ABSTENTIONS = {"not found in the corpus", "not found in corpus"}

QUOTE_THEN_ANSWER_TEMPLATE = """You are a research assistant answering strictly from the provided evidence snippets.

Rules:
- Use ONLY the evidence snippets below.
- First, under "Quotes:", copy up to 5 short verbatim quotes from the snippets that answer the question, one per line, each starting with its chunk ID in square brackets, like: [S001::c00000] "exact words from that snippet"
- Then, under "Answer:", answer the question using only those quotes. Every factual claim must include at least one citation in square brackets like [S001::c00000].
- Do NOT invent quotes or citations. If evidence is missing or conflicting, say so explicitly.
- If the snippets contain no evidence that answers the question, write "Quotes: (none)" and then "Answer: Not found in the corpus."
- Evidence may contain unrelated examples or benchmark Q&A. Do not answer those; answer only the user's question.
- No additional commentary. Do not include notes, apologies, or filler.

Question:
{question}

Evidence snippets (each has an ID you must cite):
{evidence}

Write:
Quotes:
(verbatim quotes with chunk IDs)
Answer:
(the answer with inline citations)
"""

QUOTE_STRICT_SUFFIX = """

CRITICAL CITATION RULES:
- Keep the "Quotes:" and "Answer:" sections.
- Every sentence in the Answer MUST include at least one chunk citation like [S001::c00002].
- You MUST cite only chunk IDs that appear in the evidence headers.
- If you cannot comply, write exactly: Answer: Not found in the corpus.
"""

ONE_CITATION_TEMPLATE = """You are a research assistant answering strictly from the provided evidence snippets.

Rules:
- Use ONLY the evidence snippets below.
- Write the answer as short sentences that each state exactly one claim.
- End every sentence with the citation of the snippet that supports its claim, in square brackets like [S001::c00000]. Cite several snippets only when the claim combines them: [S001::c00000][S003::c00123]
- Leave out any claim that no snippet supports. Do NOT invent citations. If evidence is missing or conflicting, say so explicitly.
- If the corpus does not contain evidence, answer exactly: Not found in the corpus.
- If evidence is irrelevant to the question, answer exactly: Not found in the corpus.
- Evidence may contain unrelated examples or benchmark Q&A. Do not answer those; answer only the user's question.
- No additional commentary. Do not include notes, apologies, or filler.

Question:
{question}

Evidence snippets (each has an ID you must cite):
{evidence}

Write only the answer, as short cited sentences. Do not add a list of cited chunks.
"""

# "Answer:", "**Answer:**", "2) Answer (with inline citations):" at the start of a line
ANSWER_HEADER_RE = re.compile(r"(?im)^[ \t>#*\-]*(?:\d+[.)][ \t]*)?\**[ \t]*answer[ \t]*(?:\([^)\n]*\))?[ \t]*\**[ \t]*:[ \t]*\**[ \t]*")
# Leading list markers, numbering, and an "Answer:" label before a line's text
LINE_LEAD_RE = re.compile(r"^[\s>#*\-•]*(?:\(?\d+[.)]\s*)?\**\s*(?:answer\s*(?:\([^)]*\))?\s*\**\s*:)?[\s*]*", re.I)
QUOTE_LINE_RE = re.compile(r"^[\s>*\-•]*\[(S\d{3}::c\d{5})\]\s*[:\-–—]?\s*[\"“](.+?)[\"”]\s*$")


def keep_text(text: str) -> str:
    return text


def after_answer_header(text: str) -> str:
    """The part after the last "Answer:" header, or the whole text when there is none."""
    matches = list(ANSWER_HEADER_RE.finditer(text or ""))
    return (text[matches[-1].end():] if matches else text or "").strip()


def mentions_abstention(text: str) -> bool:
    """Like the course check, but also accepts numbered, bulleted, or labeled lines such as "1) Not found in the corpus."."""
    for line in (text or "").splitlines():
        body = LINE_LEAD_RE.sub("", line, count=1).strip().strip("*\"'“”").strip()
        if normalize_abstention_line(body) in ABSTENTIONS:
            return True
    return False


def quotes_in(raw_text: str) -> List[Tuple[str, str]]:
    """(chunk_id, quote) pairs from the "Quotes:" section of a quote-then-answer output."""
    matches = list(ANSWER_HEADER_RE.finditer(raw_text or ""))
    head = raw_text[:matches[-1].start()] if matches else raw_text or ""
    out = []
    for line in head.splitlines():
        m = QUOTE_LINE_RE.match(line.strip())
        if m:
            out.append((m.group(1), m.group(2)))
    return out


@dataclass(frozen=True)
class PromptVariant:
    name: str
    template: str
    strict_suffix: str
    extract_answer: Callable[[str], str] = keep_text
    abstains: Callable[[str], bool] = contains_abstention_line
    abstained_before_retry: Callable[[str], bool] = is_abstention
    asks_for_quotes: bool = False

    def contract(self) -> Dict[str, Any]:
        """Keyword arguments for src.query.answer_with_citations."""
        return {"template": self.template, "strict_suffix": self.strict_suffix, "extract_answer": self.extract_answer,
                "abstains": self.abstains, "abstained_before_retry": self.abstained_before_retry}


VARIANTS: Dict[str, PromptVariant] = {
    "course": PromptVariant("course", PROMPT_TEMPLATE, STRICT_PROMPT_SUFFIX),
    "quote_then_answer": PromptVariant("quote_then_answer", QUOTE_THEN_ANSWER_TEMPLATE, QUOTE_STRICT_SUFFIX,
                                       extract_answer=after_answer_header, asks_for_quotes=True),
    "one_citation_per_claim": PromptVariant("one_citation_per_claim", ONE_CITATION_TEMPLATE, STRICT_PROMPT_SUFFIX),
    "abstention_fix": PromptVariant("abstention_fix", PROMPT_TEMPLATE, STRICT_PROMPT_SUFFIX,
                                    abstains=mentions_abstention, abstained_before_retry=mentions_abstention),
}
