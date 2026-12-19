"""Lazy query adapters: public retrieval, legacy local RAG and text generation."""

from src.application.services.query_service import QueryService
from src.core.entities.evidence import Generation


class OllamaTextProvider:
    """Bounded, non-streaming Ollama generation without a framework dependency."""

    def __init__(self, timeout=20):
        import httpx
        from src.config.config import LLM_CONFIG
        self.model = LLM_CONFIG["model"]
        self.url = LLM_CONFIG["base_url"].rstrip("/") + "/api/generate"
        self.client = httpx.Client(timeout=timeout)

    def generate(self, prompt, system_prompt=""):
        """Generate from the exact caller-prepared evidence prompt."""
        response = self.client.post(self.url, json={"model": self.model, "prompt": prompt,
            "system": system_prompt, "stream": False,
            "options": {"temperature": 0.2, "num_predict": 1024}})
        response.raise_for_status()
        result = response.json()
        return Generation(result["response"], self.model, "local", usage={
            "inputTokens": result.get("prompt_eval_count", 0), "outputTokens": result.get("eval_count", 0)})

    def close(self):
        """Close persistent HTTP connections."""
        self.client.close()


class KnowledgeRetriever:
    """Share an existing public index and reranker; fail on unknown provenance."""

    def __init__(self):
        from src.utils.index_manifest import check_manifest
        check_manifest()
        from src.embeddings.generator import EmbeddingGenerator
        from src.embeddings.vector_store import VectorStore
        from src.retrieval.hybrid_retriever import HybridRetriever
        from src.retrieval.reranker import Reranker
        self.embedder = EmbeddingGenerator()
        self.store = VectorStore()
        if not self.store.count():
            raise RuntimeError("The document index is empty; run ingestion first")
        self.hybrid = HybridRetriever(self.store, self.embedder, self.store.get_all_documents())
        self.reranker = Reranker()

    def close(self):
        """Flush embedding state and release model/index references."""
        self.embedder.finalize()
        self.reranker = self.hybrid = self.store = None

    def retrieve(self, question, top_k=5):
        """Return a bounded hybrid/reranked candidate list."""
        documents = self.hybrid.retrieve(question, top_k=top_k * 2)
        return self.reranker.rerank(question, documents, top_k=top_k)


def build_query_service(settings):
    """Construct cheap factories; neither model loads nor network calls happen here."""
    def provider():
        if settings.provider == "bedrock":
            from src.api.providers import BedrockProvider
            return BedrockProvider(settings.bedrock_region, settings.bedrock_model_id,
                                   settings.request_timeout_seconds, settings.bedrock_guardrail_id,
                                   settings.bedrock_guardrail_version)
        return OllamaTextProvider(settings.request_timeout_seconds)

    def legacy():
        from src.main import PrecisionAgricultureRAG
        from src.api.providers import LocalProvider
        return LocalProvider(PrecisionAgricultureRAG())

    return QueryService(provider_factory=provider,
                        legacy_factory=legacy if settings.provider == "local" else None,
                        retriever_factory=KnowledgeRetriever, prompt_budget=settings.query_prompt_budget)
