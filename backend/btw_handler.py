from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Generator

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from tavily import TavilyClient

from backend.models import BtwRouteDecision

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH, override=False)
else:
    load_dotenv(override=False)

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0,
)


def handle_btw(query: str) -> Generator[str, None, None]:
    """Off-topic side channel — never touches the vector store or checkpointer."""
    route_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Decide if answering this question requires a real-time web search (recent events, "
            "current prices, breaking news) or if your general knowledge is sufficient.",
        ),
        ("human", "{query}"),
    ])
    decision = (route_prompt | llm.with_structured_output(BtwRouteDecision)).invoke(
        {"query": query}
    )

    if decision.needs_web_search:
        tavily_api_key = os.getenv("TAVILY_API_KEY")
        if not tavily_api_key:
            yield "Web search was requested, but TAVILY_API_KEY is not configured."
            return

        client = TavilyClient(api_key=tavily_api_key)
        results = client.search(query, max_results=3)
        search_results = results.get("results", [])
        context = "\n\n".join(r.get("content", "") for r in search_results)
        sources = "\n".join(f"- {r.get('url', '')}" for r in search_results)

        answer_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Answer the question using the web search results below. Be concise.\n\n"
                f"Results:\n{context}\n\nSources:\n{sources}",
            ),
            ("human", "{query}"),
        ])
    else:
        answer_prompt = ChatPromptTemplate.from_messages([
            ("system", "Answer the question concisely from your general knowledge."),
            ("human", "{query}"),
        ])

    for chunk in (answer_prompt | llm).stream({"query": query}):
        content = getattr(chunk, "content", "")
        if content:
            yield content


def handle_btw_question(
    question: str,
    context: str | None = None,
    llm_override: Any = None,
    **kwargs: Any,
) -> str:
    """Compatibility wrapper expected by `app.py` for BTW questions."""
    prompt = (question or "").strip()
    if not prompt:
        return ""

    ctx = (context or kwargs.get("paper_context") or "").strip()
    effective_query = (
        f"Context:\n{ctx}\n\nQuestion: {prompt}" if ctx else prompt
    )

    if llm_override is not None and hasattr(llm_override, "invoke"):
        response = llm_override.invoke(effective_query)
        return getattr(response, "content", str(response))

    return "".join(handle_btw(effective_query)).strip()