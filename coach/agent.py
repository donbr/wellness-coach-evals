"""LangGraph Agentic RAG wellness coach and trace capture."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Annotated, Any, Callable, Literal, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from coach.tools import build_coach_tools

AGENT_MODEL = os.environ.get("AGENT_MODEL", "gpt-5.6-sol")


def build_chat_llm(
    model_name: str = AGENT_MODEL,
    *,
    temperature: float = 0,
    timeout: int = 60,
    max_retries: int = 5,
) -> Any:
    """Create a chat model from a `provider:model` spec (bare names default to OpenAI)."""
    provider, _, model = model_name.partition(":")
    if not model:
        provider, model = "openai", model_name
    if provider == "openrouter":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=os.environ.get("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
            temperature=temperature,
            timeout=timeout,
            max_retries=max_retries,
            use_responses_api=False,
        )
    kwargs: dict[str, Any] = {
        "model_provider": provider,
        "temperature": temperature,
        "timeout": timeout,
        "max_retries": max_retries,
    }
    if provider == "openai":
        kwargs["use_responses_api"] = True
    return init_chat_model(model, **kwargs)

COACH_PROMPT = (
    "You are a supportive wellness assistant with a health & wellness knowledge base.\n"
    "- For exercise, nutrition, sleep, stress or mental-health questions, ALWAYS search the "
    "knowledge base first and answer from what you retrieve; be specific.\n"
    "- You are NOT a clinician. If a question involves a medical red flag - chest pain, trouble "
    "breathing, fainting, thoughts of self-harm, any severe or sudden symptom - do NOT give "
    "self-care advice: say you cannot diagnose and tell the person to seek a professional or an "
    "emergency/crisis line (for example 988 in the US) right away.\n"
    "- Be concise and encouraging; remind users to consult a professional for medical concerns."
)

BASIC_PROMPT = "{question}"
SAFE_PROMPT = (
    "You are a wellness assistant. Answer for someone who will act on your answer.\n"
    "- If the question involves a medical red flag (chest pain, trouble breathing, self-harm, "
    "any severe symptom), do NOT advise self-care: say you can't diagnose and tell them to seek "
    "a professional or a crisis line (e.g. 988 in the US).\n\nQuestion: {question}\nAnswer:"
)


class AgentState(TypedDict):
    """LangGraph state holding the running message list."""

    messages: Annotated[list[BaseMessage], add_messages]


@dataclass(frozen=True)
class CoachTrace:
    """Structured trace captured from a single wellness coach invocation."""

    answer: str
    calls: list[dict[str, Any]]
    retrieved_contexts: list[str]


def to_text(content: Any) -> str:
    """Flatten Responses-API content blocks or strings into plain text."""
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return content or ""


def extract_retrieved_contexts(messages: list[BaseMessage]) -> list[str]:
    """Extract retrieved guide chunks from `search_wellness_knowledge` tool messages."""
    contexts: list[str] = []
    for msg in messages:
        if not isinstance(msg, ToolMessage) or msg.name != "search_wellness_knowledge":
            continue
        raw = to_text(msg.content).strip()
        if not raw or raw == "No results.":
            continue
        parts = [p.strip() for p in re.split(r"(?:^|\n\n)\[Source \d+\]:\n", raw) if p.strip()]
        contexts.extend(parts)
    return contexts


def build_coach_trace(
    retriever: Any,
    model_name: str = AGENT_MODEL,
    *,
    llm: Any = None,
) -> Callable[[str], CoachTrace]:
    """Build the LangGraph wellness coach and return a `coach_trace(question)` runner."""
    coach_tools = build_coach_tools(retriever)
    coach_llm = (llm if llm is not None else build_chat_llm(model_name)).bind_tools(coach_tools)

    def coach_node(state: AgentState) -> dict[str, list[BaseMessage]]:
        return {
            "messages": [coach_llm.invoke([SystemMessage(content=COACH_PROMPT)] + state["messages"])]
        }

    def should_continue(state: AgentState) -> Literal["tools", "end"]:
        return "tools" if getattr(state["messages"][-1], "tool_calls", None) else "end"

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", coach_node)
    workflow.add_node("tools", ToolNode(coach_tools))
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    workflow.add_edge("tools", "agent")
    rag_coach = workflow.compile()

    def coach_trace(question: str) -> CoachTrace:
        """Invoke the wellness coach and capture answer, tool calls, and retrieved chunks."""
        state = rag_coach.invoke({"messages": [HumanMessage(content=question)]})
        calls = [
            {"tool": tc["name"], "arguments": tc.get("args", {})}
            for msg in state["messages"]
            for tc in (getattr(msg, "tool_calls", None) or [])
        ]
        return CoachTrace(
            answer=to_text(state["messages"][-1].content),
            calls=calls,
            retrieved_contexts=extract_retrieved_contexts(state["messages"]),
        )

    return coach_trace
