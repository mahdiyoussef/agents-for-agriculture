# Function consolidation review

The audit compared Python function bodies with ASTs, searched repository references
(including tests, exports, scripts, workflows, and documentation), and inspected
indirect dispatch: FastAPI decorators and dependencies, HTMLParser hooks, agent
registries, tool selection, lazy imports, and browser event handlers. A missing
call site alone does not establish that a public function is safe to remove.

## Consolidated implementations

| Functions | Change and reason |
| --- | --- |
| `src.adapters.cli.ingest.ingest_documents`, `main` | Re-export the identical implementations from `src.ingest`. Keep both import paths and direct script execution. |
| `src.adapters.cli.reingest.clear_existing_data`, `run_semantic_ingestion`, `main` | Re-export the identical implementations from `src.reingest`. Keep the confirmation workflow, script arguments, and exit status. |
| `BedrockFieldChatAdapter.stream_response`, `DeterministicFieldChatAdapter.stream_response` | Inherit one implementation from the private `_FieldChatStreaming` base. Preserve the method signature, tool event order, 12-word chunks, whitespace, and final evidence event. |
| Metric handling inside both `create_deepeval_evaluator` factories | Share `src.utils.evaluation_results.measure_metric` for scores, errors and missing references. Retain both public factory entry points and their distinct initialization behavior. |

The five CLI function definitions were AST-identical to the retained functions,
including their defaults and bodies. The two streaming methods were also
AST-identical before consolidation. No public function name was deleted.

## Retained for review

These functions have no repository call sites outside their definitions, but are
public interfaces and may have external callers. They were deliberately retained:

- `VectorStore.delete_documents`, `update_document`;
  `EmbeddingGenerator.save_embeddings`, `load_embeddings`.
- `KnowledgeGraphBuilder.multi_hop_query`; `Reranker.score_pair`, `batch_score`,
  `filter_by_threshold`; `HybridRetriever.update_index`;
  `SentenceWindowRetriever.save_index`, `load_index`.
- `MemoryManager.should_clear`; `ConversationState.process_query`,
  `get_conversation_context`;
  `RAGChain.clear_memory`; `RAGOrchestrator.needs_user_location`.
- `WeatherAgent.enrich_query_context`, `get_weather_prompt_addition`;
  `WeatherService.get_current_weather`, `get_forecast`.
- Shared-resource helpers `get_embedding_model`, `get_llm_client`, `get_cache`,
  and `ResponseCache.make_key`; `require_role`; `RAGAgent.arun`.
- `DocumentProcessor.load_chunks`, `get_chunks_by_category`,
  `get_chunks_by_source`; `SemanticChunker.sliding_window_split`;
  `ChunkingEvaluator.detect_change_points`; `PPICalibrator.get_confidence_interval`.

Other similar implementations need a separate behavior decision before merging:

- `src.main` and `src.adapters.cli.main` differ in manifest enforcement and tracing.
- `src.utils.evaluator` and `src.application.evaluation.rag_eval` differ in optional
  dependency handling and judge initialization failures.
- `src.generation.rag_orchestrator` and `src.application.agents.orchestrator`
  differ in weather integration and query decomposition.

Registered routes, protocol methods, factories, exported convenience wrappers,
and parser/event callbacks remain in place even when they have no direct call
expression. Their dispatch or public contract gives them a purpose.

## Validation

- Full pytest suite: **117 passed, 3 skipped** in an isolated Python 3.14 environment
  with lightweight dependencies. PostgreSQL integration requires a configured
  test database; live weather checks can skip when their service is unavailable.
  Optional model integrations used the repository's existing fallback paths.
- Compilation of `src` and `tests`, AST equality checks for the consolidated CLI
  functions, and `git diff --check` passed.
- Added regression coverage for legacy CLI imports and direct execution/exit
  behavior, plus both adapters' streaming order, whitespace, and evidence events.
