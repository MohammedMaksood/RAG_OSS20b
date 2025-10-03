"""
LangGraph workflow for advanced multi-step retrieval.
Implements query rewriting and multi-source retrieval routing.
"""

from typing import Any, Dict, List, Literal, TypedDict

from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph
from loguru import logger

from src.rag.prompts import create_query_classifier_prompt, create_query_rewrite_prompt
from src.retrieval.qdrant_retriever import (
    create_hadith_retriever,
    create_quran_retriever,
    create_retriever,
    create_scholarly_retriever,
)
from src.utils.config import get_settings


class GraphState(TypedDict):
    """State for the LangGraph workflow."""

    question: str
    query_type: str
    rewritten_queries: List[str]
    documents: List[Document]
    answer: str
    error: str


class AdvancedRetrievalGraph:
    """LangGraph-based advanced retrieval workflow."""

    def __init__(self):
        """Initialize the advanced retrieval graph."""
        self.settings = get_settings()

        # Initialize LLM for query processing
        self.llm = ChatOllama(
            model=self.settings.ollama_model,
            base_url=self.settings.ollama_host,
            temperature=0.3,  # Lower temperature for classification
        )

        # Initialize retrievers
        self.general_retriever = create_retriever()
        self.quran_retriever = create_quran_retriever()
        self.hadith_retriever = create_hadith_retriever()
        self.scholarly_retriever = create_scholarly_retriever()

        # Build graph
        self.graph = self._build_graph()

        logger.info("Advanced retrieval graph initialized")

    def _classify_query(self, state: GraphState) -> GraphState:
        """Classify the query type to route to appropriate retriever.

        Args:
            state: Current graph state

        Returns:
            Updated state with query_type
        """
        question = state["question"]

        try:
            # Use LLM to classify query
            classifier_prompt = create_query_classifier_prompt()
            chain = classifier_prompt | self.llm

            result = chain.invoke({"query": question})
            query_type = result.content.strip().lower()

            # Map to valid query types
            if "quran" in query_type:
                query_type = "quran"
            elif "hadith" in query_type:
                query_type = "hadith"
            elif "fiqh" in query_type or "scholarly" in query_type:
                query_type = "scholarly"
            else:
                query_type = "general"

            state["query_type"] = query_type
            logger.info(f"Classified query as: {query_type}")

        except Exception as e:
            logger.error(f"Query classification failed: {e}")
            state["query_type"] = "general"

        return state

    def _rewrite_query(self, state: GraphState) -> GraphState:
        """Generate alternative query formulations.

        Args:
            state: Current graph state

        Returns:
            Updated state with rewritten_queries
        """
        question = state["question"]

        try:
            # Generate query rewrites
            rewrite_prompt = create_query_rewrite_prompt()
            chain = rewrite_prompt | self.llm

            result = chain.invoke({"original_query": question})

            # Parse the result to extract alternative queries
            rewrites = [question]  # Include original
            content = result.content.strip()

            # Simple parsing: split by numbered lines
            lines = content.split("\n")
            for line in lines:
                line = line.strip()
                if line and not line.startswith("**"):
                    # Remove numbering (1., 2., etc.)
                    if ". " in line:
                        clean_query = line.split(". ", 1)[1] if ". " in line else line
                        rewrites.append(clean_query.strip())

            state["rewritten_queries"] = rewrites[:3]  # Keep top 3
            logger.info(f"Generated {len(rewrites)} query variations")

        except Exception as e:
            logger.error(f"Query rewriting failed: {e}")
            state["rewritten_queries"] = [question]

        return state

    def _retrieve_documents(self, state: GraphState) -> GraphState:
        """Retrieve documents based on query type and rewrites.

        Args:
            state: Current graph state

        Returns:
            Updated state with documents
        """
        query_type = state.get("query_type", "general")
        queries = state.get("rewritten_queries", [state["question"]])

        # Select retriever based on query type
        if query_type == "quran":
            retriever = self.quran_retriever
        elif query_type == "hadith":
            retriever = self.hadith_retriever
        elif query_type == "scholarly":
            retriever = self.scholarly_retriever
        else:
            retriever = self.general_retriever

        # Retrieve documents for all query variations
        all_docs = []
        seen_contents = set()

        for query in queries:
            try:
                docs = retriever.get_relevant_documents(query)

                # Deduplicate based on content
                for doc in docs:
                    content_hash = hash(doc.page_content[:200])
                    if content_hash not in seen_contents:
                        seen_contents.add(content_hash)
                        all_docs.append(doc)

            except Exception as e:
                logger.error(f"Retrieval failed for query '{query}': {e}")
                continue

        # Sort by score and take top results
        all_docs.sort(key=lambda d: d.metadata.get("score", 0), reverse=True)
        state["documents"] = all_docs[: self.settings.retrieval_top_k]

        logger.info(f"Retrieved {len(state['documents'])} unique documents")
        return state

    def _route_query(self, state: GraphState) -> Literal["rewrite", "retrieve"]:
        """Decide whether to rewrite query or directly retrieve.

        Args:
            state: Current graph state

        Returns:
            Next node to execute
        """
        # Simple heuristic: rewrite if query is short or general
        question = state["question"]

        if len(question.split()) < 5:
            return "rewrite"
        else:
            return "retrieve"

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow.

        Returns:
            Compiled StateGraph
        """
        workflow = StateGraph(GraphState)

        # Add nodes
        workflow.add_node("classify", self._classify_query)
        workflow.add_node("rewrite", self._rewrite_query)
        workflow.add_node("retrieve", self._retrieve_documents)

        # Add edges
        workflow.set_entry_point("classify")

        # After classification, decide whether to rewrite
        workflow.add_conditional_edges(
            "classify",
            self._route_query,
            {
                "rewrite": "rewrite",
                "retrieve": "retrieve",
            },
        )

        # After rewriting, always retrieve
        workflow.add_edge("rewrite", "retrieve")

        # After retrieval, end
        workflow.add_edge("retrieve", END)

        return workflow.compile()

    def invoke(self, question: str) -> Dict[str, Any]:
        """Invoke the advanced retrieval workflow.

        Args:
            question: User's question

        Returns:
            Dictionary with retrieved documents and metadata
        """
        try:
            # Initialize state
            initial_state = {
                "question": question,
                "query_type": "",
                "rewritten_queries": [],
                "documents": [],
                "answer": "",
                "error": "",
            }

            # Run graph
            result = self.graph.invoke(initial_state)

            return {
                "documents": result.get("documents", []),
                "query_type": result.get("query_type", "general"),
                "rewritten_queries": result.get("rewritten_queries", []),
            }

        except Exception as e:
            logger.error(f"Graph execution failed: {e}")
            return {
                "documents": [],
                "query_type": "error",
                "rewritten_queries": [],
                "error": str(e),
            }


# Global graph instance
_retrieval_graph: Any = None


def get_retrieval_graph() -> AdvancedRetrievalGraph:
    """Get or create the global retrieval graph instance.

    Returns:
        AdvancedRetrievalGraph instance
    """
    global _retrieval_graph
    if _retrieval_graph is None:
        _retrieval_graph = AdvancedRetrievalGraph()
    return _retrieval_graph


def retrieve_with_graph(question: str) -> Dict[str, Any]:
    """Convenience function to use advanced retrieval.

    Args:
        question: User's question

    Returns:
        Retrieval results dictionary
    """
    graph = get_retrieval_graph()
    return graph.invoke(question)
