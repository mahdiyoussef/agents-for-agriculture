"""LLM provider adapters for local Ollama, AWS Bedrock, and field-chat tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterator, Protocol, runtime_checkable


from src.core.entities.evidence import Generation
from src.utils.tracing import span


@dataclass(frozen=True)
class ToolSpec:
    """Typed tool declaration exposed to field-chat model adapters."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class ChatEvent:
    """Structured streaming event emitted during field-chat execution."""

    event: str
    data: dict[str, Any]


@runtime_checkable
class FieldChatAdapter(Protocol):
    """Additive interface for field chat with tool calls, images, and streaming."""

    def generate_with_tools(
        self,
        question: str,
        system_prompt: str,
        tools: tuple[ToolSpec, ...],
        tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
        *,
        images: tuple[bytes, ...] = (),
        max_rounds: int = 4,
    ) -> Generation:
        """Execute a bounded tool-assisted conversation turn."""
        ...

    def stream_response(
        self,
        narrative: str,
        *,
        tool_traces: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[ChatEvent]:
        """Stream tool progress and narrative chunks before final evidence."""
        ...


class BedrockProvider:
    """Minimal Bedrock Runtime adapter for Anthropic-compatible models."""

    def __init__(
        self,
        region: str,
        model_id: str,
        timeout: float = 20,
        guardrail_id: str = "",
        guardrail_version: str = "DRAFT",
    ):
        try:
            import boto3
            from botocore.config import Config
        except ImportError as exc:
            raise RuntimeError("boto3 is required for the Bedrock provider") from exc
        self.model_id = model_id
        self.guardrail_id = guardrail_id
        self.guardrail_version = guardrail_version
        self.client = boto3.client(
            "bedrock-runtime",
            region_name=region,
            config=Config(read_timeout=timeout, retries={"max_attempts": 2}),
        )

    def close(self):
        """Release persistent SDK transport connections on application shutdown."""
        self.client.close()

    def _base_kwargs(self, system_prompt: str = "") -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "modelId": self.model_id,
            "inferenceConfig": {"maxTokens": 1024, "temperature": 0.2},
        }
        if system_prompt:
            kwargs["system"] = [{"text": system_prompt}]
        if self.guardrail_id:
            kwargs["guardrailConfig"] = {
                "guardrailIdentifier": self.guardrail_id,
                "guardrailVersion": self.guardrail_version,
                "trace": "disabled",
            }
        return kwargs

    def generate(self, prompt: str, system_prompt: str = "", *, images: tuple[bytes, ...] = ()) -> Generation:
        content: list[dict[str, Any]] = [{"text": prompt}]
        content.extend({"image": {"format": "png", "source": {"bytes": image}}} for image in images)
        kwargs = self._base_kwargs(system_prompt)
        kwargs["messages"] = [{"role": "user", "content": content}]
        response = self.client.converse(**kwargs)
        text = "".join(item.get("text", "") for item in response["output"]["message"]["content"])
        return Generation(text, self.model_id, "bedrock", usage=response.get("usage", {}))

    def converse_with_tools(
        self,
        prompt: str,
        system_prompt: str,
        tools: tuple[ToolSpec, ...],
        tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
        *,
        images: tuple[bytes, ...] = (),
        max_rounds: int = 4,
    ) -> tuple[Generation, list[dict[str, Any]]]:
        """Run a bounded Bedrock Converse tool-calling loop with approved PNG previews."""
        content: list[dict[str, Any]] = [{"text": prompt}]
        content.extend({"image": {"format": "png", "source": {"bytes": image}}} for image in images)
        messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
        tool_config = {
            "tools": [
                {
                    "toolSpec": {
                        "name": spec.name,
                        "description": spec.description,
                        "inputSchema": {"json": spec.input_schema},
                    }
                }
                for spec in tools
            ]
        }
        traces: list[dict[str, Any]] = []
        allowed = {spec.name for spec in tools}

        usage: dict[str, int] = {}
        for _ in range(max_rounds):
            kwargs = self._base_kwargs(system_prompt)
            kwargs["messages"] = messages
            kwargs["toolConfig"] = tool_config
            with span("generate") as stage:
                response = self.client.converse(**kwargs)
                for key, value in response.get("usage", {}).items():
                    if type(value) is int and value >= 0:
                        stage.set(key, value)
                        usage[key] = usage.get(key, 0) + value
            assistant_message = response["output"]["message"]
            messages.append(assistant_message)
            tool_uses = [block["toolUse"] for block in assistant_message.get("content", []) if "toolUse" in block]
            if not tool_uses or response.get("stopReason") != "tool_use":
                text = "".join(block.get("text", "") for block in assistant_message.get("content", []))
                return Generation(text, self.model_id, "bedrock", usage=usage), traces

            tool_results = []
            for use in tool_uses:
                name = use["name"]
                tool_input = use.get("input", {})
                if name not in allowed:
                    output = {"error": f"Tool '{name}' is not permitted"}
                else:
                    with span("model.tool"):
                        output = tool_executor(name, tool_input)
                traces.append({"tool": name, "input": tool_input})
                tool_results.append({
                    "toolResult": {
                        "toolUseId": use["toolUseId"],
                        "content": [{"json": output}],
                    }
                })
            messages.append({"role": "user", "content": tool_results})

        return Generation("", self.model_id, "bedrock", usage=usage), traces


class _FieldChatStreaming:
    """Shared event ordering and narrative chunking for field-chat adapters."""

    def stream_response(
        self,
        narrative: str,
        *,
        tool_traces: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[ChatEvent]:
        for trace in tool_traces or ():
            yield ChatEvent("tool", trace)
        words = narrative.split(" ")
        for idx in range(0, len(words), 12):
            chunk = " ".join(words[idx:idx + 12])
            if idx + 12 < len(words):
                chunk += " "
            yield ChatEvent("delta", {"text": chunk})
        if metadata:
            yield ChatEvent("evidence", metadata)


class BedrockFieldChatAdapter(_FieldChatStreaming):
    """Field-chat adapter using Bedrock Converse for tool calls, images, and streaming."""

    def __init__(self, provider: BedrockProvider):
        self.provider = provider

    def generate_with_tools(
        self,
        question: str,
        system_prompt: str,
        tools: tuple[ToolSpec, ...],
        tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
        *,
        images: tuple[bytes, ...] = (),
        max_rounds: int = 4,
    ) -> Generation:
        generation, _ = self.provider.converse_with_tools(
            question, system_prompt, tools, tool_executor, images=images, max_rounds=max_rounds,
        )
        return generation


class DeterministicFieldChatAdapter(_FieldChatStreaming):
    """Text-path field-chat adapter backed purely by verified tool measurements."""

    def generate_with_tools(
        self,
        question: str,
        system_prompt: str,
        tools: tuple[ToolSpec, ...],
        tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
        *,
        images: tuple[bytes, ...] = (),
        max_rounds: int = 4,
    ) -> Generation:
        summary = tool_executor("get_field_summary", {})
        return Generation(str(summary.get("summary_text", "")), "deterministic-field-chat", "local")


class LocalProvider:
    """Adapter around the existing RAG pipeline."""

    def __init__(self, rag_system: Any):
        self.rag_system = rag_system

    def close(self):
        """Flush and release the shared legacy embedding model when supported."""
        embedder = getattr(self.rag_system, "embedding_generator", None)
        finalize = getattr(embedder, "finalize", None)
        if callable(finalize):
            finalize()

    def generate(self, prompt: str, system_prompt: str = "", *, top_k: int | None = None,
                 use_memory: bool | None = None) -> Generation:
        kwargs = {}
        if top_k is not None:
            kwargs["top_k"] = top_k
        if use_memory is not None:
            kwargs["use_memory"] = use_memory
        result = self.rag_system.query(prompt, **kwargs)
        answer = result.get("answer", str(result)) if isinstance(result, dict) else str(result)
        sources = [source for source in result.get("sources", []) if isinstance(source, str)] if isinstance(result, dict) else []
        return Generation(answer, "configured-local", "local", sources=list(dict.fromkeys(sources)))
