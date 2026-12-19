"""
Main RAG System Application
- Complete RAG pipeline
- Interactive query interface
- Document ingestion support
"""
import sys
import json
from pathlib import Path
from typing import Optional

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.config import logger
from src.document_processing.processor import DocumentProcessor
from src.embeddings.generator import EmbeddingGenerator
from src.embeddings.vector_store import VectorStore
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.query_enhancer import QueryEnhancer
from src.retrieval.reranker import Reranker
from src.retrieval.query_router import QueryRouter
from src.knowledge_graph.graph_builder import KnowledgeGraphBuilder
from src.generation.memory_manager import MemoryManager
from src.generation.rag_chain import RAGChain
from src.generation.rag_orchestrator import RAGOrchestrator
from src.utils.evaluator import AgronomistAuditor
from src.utils.tracing import span
from src.utils.index_manifest import check_manifest


class PrecisionAgricultureRAG:
    """
    Complete RAG system for Precision Agriculture Water Management.
    
    Combines:
    - Hybrid retrieval (semantic + keyword)
    - Query enhancement (multi-query, expansion)
    - Cross-encoder reranking
    - Knowledge graph context
    - Conversation memory
    - LLM generation with citations
    """
    
    def __init__(self, load_existing: bool = True):
        """
        Initialize the RAG system.
        
        Args:
            load_existing: Load existing vector store and knowledge graph
        """
        logger.info("Initializing Precision Agriculture RAG System...")
        
        # Initialize components
        self.embedding_generator = EmbeddingGenerator()
        self.vector_store = VectorStore()
        self.knowledge_graph = KnowledgeGraphBuilder()
        self.query_enhancer = QueryEnhancer()
        self.reranker = Reranker()
        self.query_router = QueryRouter()  # Smart query routing
        self.memory = MemoryManager()
        self.auditor = None  # Lazy-loaded evaluator
        self._manifest_ok = True  # Set False by manifest check in _load_existing_data
        
        # Hybrid retriever (initialized after loading documents)
        self.hybrid_retriever: Optional[HybridRetriever] = None
        
        # RAG chain and orchestrator
        self.rag_chain: Optional[RAGChain] = None
        self.orchestrator: Optional[RAGOrchestrator] = None
        
        if load_existing:
            self._load_existing_data()
    
    def _load_existing_data(self):
        """Load existing vector store and knowledge graph."""
        # Check if vector store has documents
        doc_count = self.vector_store.count()
        
        if doc_count == 0:
            logger.warning("Vector store is empty. Run ingestion first.")
            return
        
        logger.info(f"Loaded vector store with {doc_count} documents")

        # P0.5: refuse to serve on an embedder/index mismatch (R2: reversible
        # via GA_RAG_ALLOW_MANIFEST_MISMATCH=1).
        try:
            man = check_manifest()
            logger.info(f"Index manifest OK: {man['stored']}")
            self._manifest_ok = True
        except RuntimeError as e:
            logger.error(str(e))
            self._manifest_ok = False

        # Load knowledge graph
        self.knowledge_graph.load()
        
        # Get all documents for hybrid retriever
        documents = self.vector_store.get_all_documents()
        
        # Initialize hybrid retriever
        self.hybrid_retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedding_generator=self.embedding_generator,
            documents=documents
        )
        
        # Initialize RAG chain
        self.rag_chain = RAGChain(
            retriever=self.hybrid_retriever,
            memory=self.memory
        )
        
        # Attach knowledge graph to retriever for context
        self.hybrid_retriever.knowledge_graph = self.knowledge_graph
        
        # Initialize RAG Orchestrator (ReAct-style)
        self.orchestrator = RAGOrchestrator(
            hybrid_retriever=self.hybrid_retriever,
            knowledge_graph=self.knowledge_graph,
            embedding_generator=self.embedding_generator,
            memory_manager=self.memory
        )
        
        logger.info("RAG system initialized and ready!")
    
    def query(
        self,
        question: str,
        top_k: int = 5,
        use_reranking: bool = True,
        use_query_enhancement: bool = True,
        use_kg_context: bool = True,
        *, use_memory: bool = True,
    ) -> dict:
        """
        Query the RAG system.
        
        Args:
            question: User question
            top_k: Number of final documents
            use_reranking: Apply cross-encoder reranking
            use_query_enhancement: Use multi-query and expansion
            use_kg_context: Include knowledge graph context
        
        Returns:
            Response dictionary with answer, sources, confidence
        """
        if self.hybrid_retriever is None:
            return {
                "answer": "System not initialized. Please run document ingestion first.",
                "sources": [],
                "confidence": 0.0
            }
        if getattr(self, "_manifest_ok", True) is False:
            return {
                "answer": ("Refusing to query: index manifest mismatch (embedder/chunker/corpus "
                           "changed since ingest). Re-run ingestion or set "
                           "GA_RAG_ALLOW_MANIFEST_MISMATCH=1 to override."),
                "sources": [],
                "confidence": 0.0,
                "evidence_strength": "low",
            }

        logger.info("Processing query (%d characters)", len(question))

        # Smart query routing - get optimal strategy based on intent
        with span("route", {"question_chars": len(question)}) as s:
            strategy, intent, routing_confidence = self.query_router.get_strategy(question)
            s.set("intent", intent.value)
            s.set("routing_confidence", round(routing_confidence, 3))
        
        # Adjust parameters based on strategy
        effective_top_k = top_k
        use_query_enhancement = use_query_enhancement and strategy.use_query_expansion
        use_kg_context = use_kg_context and strategy.use_graph
        
        logger.info(f"Query intent: {intent.value}, routing confidence: {routing_confidence:.2f}")
        
        # Query enhancement
        all_queries = [question]
        if use_query_enhancement:
            all_queries = self.query_enhancer.get_all_queries(question)
            logger.info(f"Generated {len(all_queries)} query variations")

        
        # Retrieve documents using all query variations
        all_docs = {}
        with span("retrieve", {"num_variants": len(all_queries),
                               "top_k": effective_top_k * 2}) as s:
            for q in all_queries:
                docs = self.hybrid_retriever.retrieve(q, top_k=effective_top_k * 2)
                for doc in docs:
                    doc_id = doc.get("id", doc.get("chunk_id"))
                    if doc_id not in all_docs:
                        all_docs[doc_id] = doc
                    else:
                        # Keep higher score
                        if doc.get("retrieval_score", 0) > all_docs[doc_id].get("retrieval_score", 0):
                            all_docs[doc_id] = doc
            s.set("num_candidates", len(all_docs))
        
        # Convert to list and sort by score
        documents = sorted(
            all_docs.values(),
            key=lambda x: x.get("retrieval_score", 0),
            reverse=True
        )[:effective_top_k * 2]  # Keep more for reranking
        
        # Reranking
        if use_reranking and documents:
            with span("rerank", {"num_candidates": len(documents),
                                 "top_k": effective_top_k}):
                documents = self.reranker.rerank(question, documents, top_k=effective_top_k)
            logger.info(f"Reranked to {len(documents)} documents")
        else:
            documents = documents[:effective_top_k]
        
        # Get knowledge graph context
        kg_context = ""
        if use_kg_context:
            kg_context = self.knowledge_graph.get_context_for_query(question)
        
        # Generate response
        response = self.rag_chain.generate_response(
            question=question,
            documents=documents,
            knowledge_graph_context=kg_context,
            use_memory=use_memory
        )
        # Store last retrieved docs for evaluation
        self._last_documents = documents
        self._last_query = question
        
        return response
    
    def chat(self):
        """Interactive chat loop."""
        print("\n" + "="*60)
        print("PRECISION AGRICULTURE WATER MANAGEMENT RAG SYSTEM")
        print("="*60)
        print("Ask questions about water management, irrigation, sensors, etc.")
        print("Commands:")
        print("  /react  - Use ReAct reasoning (structured output)")
        print("  /clear  - Clear conversation memory")
        print("  /eval   - Evaluate last response")
        print("  /help   - Show commands")
        print("  /quit   - Exit")
        print("="*60 + "\n")
        
        if self.hybrid_retriever is None:
            print("WARNING: System not fully initialized. Please run ingestion first:")
            print("   python src/ingest.py")
            print()
        
        while True:
            try:
                question = input("You: ").strip()
                
                if not question:
                    continue
                
                # Handle commands
                if question.lower() == "/quit":
                    print("Goodbye!")
                    break
                elif question.lower() == "/clear":
                    self.memory.clear()
                    print("Memory cleared.\n")
                    continue
                elif question.lower() == "/help":
                    print("Commands: /react, /clear, /eval, /quit, /help")
                    print("  /react  - Use ReAct reasoning for structured output")
                    continue
                elif question.lower().startswith("/react"):
                    # Extract the actual query after /react
                    react_query = question[6:].strip()
                    if not react_query:
                        react_query = input("Enter your question: ").strip()
                    if react_query and self.orchestrator:
                        result = self.orchestrator.run(react_query)
                        print("\n" + result.to_markdown())
                        print(f"\nConfidence: {result.confidence:.0%}")
                        print()
                        self._last_documents = []
                        self._last_query = react_query
                        self._last_response = result.raw_answer
                    else:
                        print("Orchestrator not initialized or empty query.\n")
                    continue
                elif question.lower() == "/eval":
                    if hasattr(self, '_last_documents') and self._last_documents:
                        if self.auditor is None:
                            self.auditor = AgronomistAuditor()
                        result = self.auditor.evaluate(
                            self._last_query,
                            self._last_documents,
                            self._last_response
                        )
                        print("\n=== EVALUATION RESULT ===")
                        print(result.to_json())
                        print()
                    else:
                        print("No previous response to evaluate. Ask a question first.\n")
                    continue
                
                # Query the system
                response = self.query(question)
                
                print(f"\nAssistant: {response['answer']}")
                
                if response.get('sources'):
                    print(f"\nSources: {', '.join(set(response['sources'][:3]))}")
                
                print(f"Confidence: {response['confidence']:.0%}")
                print()
                
                # Store for evaluation
                self._last_response = response['answer']
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                logger.error(f"Error processing query: {e}")
                print(f"Error: {e}\n")
    
    def get_system_info(self) -> dict:
        """Get system information and statistics."""
        info = {
            "vector_store_count": self.vector_store.count(),
            "knowledge_graph_stats": self.knowledge_graph.get_statistics() if self.knowledge_graph.graph.number_of_nodes() > 0 else {},
            "memory_size": len(self.memory.get_messages()) if self.memory else 0,
        }
        return info


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Precision Agriculture RAG System")
    parser.add_argument(
        "--info",
        action="store_true",
        help="Show system information"
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Run a single query"
    )
    args = parser.parse_args()
    
    # Initialize system
    rag = PrecisionAgricultureRAG()
    
    if args.info:
        info = rag.get_system_info()
        print(json.dumps(info, indent=2, default=str))
    elif args.query:
        response = rag.query(args.query)
        print(f"Answer: {response['answer']}")
        print(f"Sources: {response['sources']}")
        print(f"Confidence: {response['confidence']}")
    else:
        rag.chat()


if __name__ == "__main__":
    main()
