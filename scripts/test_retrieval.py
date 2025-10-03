"""
Script to test retrieval quality and benchmark performance.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import List, Dict

from loguru import logger
from tabulate import tabulate

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag.chain import ask_question
from src.retrieval.qdrant_retriever import create_retriever
from src.ingestion.vectorize import get_vector_store


# Test queries with expected source types
TEST_QUERIES = [
    {
        "query": "What does the Quran say about patience?",
        "expected_source": "quran",
        "description": "Quran-specific query",
    },
    {
        "query": "Tell me a hadith about honesty",
        "expected_source": "hadith",
        "description": "Hadith-specific query",
    },
    {
        "query": "What are the pillars of Islam?",
        "expected_source": "general",
        "description": "General Islamic knowledge",
    },
    {
        "query": "Explain the concept of Tawheed",
        "expected_source": "general",
        "description": "Islamic theology",
    },
    {
        "query": "What is the importance of prayer in Islam?",
        "expected_source": "general",
        "description": "Islamic practice",
    },
]


def setup_logging(verbose: bool = False):
    """Configure logging.

    Args:
        verbose: Enable verbose logging
    """
    level = "DEBUG" if verbose else "INFO"
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level=level,
    )


def test_retrieval_accuracy(queries: List[Dict], top_k: int = 5) -> Dict:
    """Test retrieval accuracy with sample queries.

    Args:
        queries: List of test query dictionaries
        top_k: Number of results to retrieve

    Returns:
        Dictionary with test results
    """
    logger.info(f"Testing retrieval with {len(queries)} queries...")

    retriever = create_retriever(top_k=top_k)
    results = []

    total_time = 0
    successful = 0

    for i, test_case in enumerate(queries, 1):
        query = test_case["query"]
        expected_source = test_case["expected_source"]

        logger.info(f"\nTest {i}/{len(queries)}: {query}")

        try:
            start_time = time.time()
            documents = retriever.get_relevant_documents(query)
            retrieval_time = time.time() - start_time

            total_time += retrieval_time

            if documents:
                # Check if expected source type is present
                source_types = [doc.metadata.get("source_type") for doc in documents]
                has_expected = expected_source in source_types or expected_source == "general"

                avg_score = sum(doc.metadata.get("score", 0) for doc in documents) / len(
                    documents
                )

                if has_expected or avg_score > 0.7:
                    successful += 1
                    status = "✓ PASS"
                else:
                    status = "✗ FAIL"

                logger.info(
                    f"  {status} | Retrieved: {len(documents)} docs | "
                    f"Avg Score: {avg_score:.3f} | Time: {retrieval_time:.3f}s"
                )

                # Show top result
                top_doc = documents[0]
                logger.info(f"  Top source: {top_doc.metadata.get('source_type', 'unknown')}")
                logger.info(f"  Content preview: {top_doc.page_content[:150]}...")

                results.append(
                    {
                        "Query": query[:50] + "..." if len(query) > 50 else query,
                        "Docs": len(documents),
                        "Avg Score": f"{avg_score:.3f}",
                        "Time (s)": f"{retrieval_time:.3f}",
                        "Status": "PASS" if has_expected or avg_score > 0.7 else "FAIL",
                    }
                )

            else:
                logger.warning("  ✗ FAIL | No documents retrieved")
                results.append(
                    {
                        "Query": query[:50] + "..." if len(query) > 50 else query,
                        "Docs": 0,
                        "Avg Score": "0.000",
                        "Time (s)": f"{retrieval_time:.3f}",
                        "Status": "FAIL",
                    }
                )

        except Exception as e:
            logger.error(f"  ✗ ERROR | {e}")
            results.append(
                {
                    "Query": query[:50] + "..." if len(query) > 50 else query,
                    "Docs": "ERROR",
                    "Avg Score": "N/A",
                    "Time (s)": "N/A",
                    "Status": "ERROR",
                }
            )

    # Calculate metrics
    avg_time = total_time / len(queries) if queries else 0
    success_rate = (successful / len(queries)) * 100 if queries else 0

    return {
        "results": results,
        "total_queries": len(queries),
        "successful": successful,
        "success_rate": success_rate,
        "avg_retrieval_time": avg_time,
    }


def test_end_to_end(queries: List[str]) -> Dict:
    """Test end-to-end RAG pipeline.

    Args:
        queries: List of query strings

    Returns:
        Dictionary with test results
    """
    logger.info(f"\nTesting end-to-end RAG with {len(queries)} queries...")

    results = []
    total_time = 0
    successful = 0

    for i, query in enumerate(queries, 1):
        logger.info(f"\nTest {i}/{len(queries)}: {query}")

        try:
            start_time = time.time()
            result = ask_question(query)
            response_time = time.time() - start_time

            total_time += response_time

            answer = result.get("answer", "")
            sources = result.get("sources", [])

            if answer and sources:
                successful += 1
                status = "✓ PASS"
            else:
                status = "✗ FAIL"

            logger.info(
                f"  {status} | Sources: {len(sources)} | "
                f"Answer length: {len(answer)} chars | Time: {response_time:.3f}s"
            )
            logger.info(f"  Answer preview: {answer[:150]}...")

            results.append(
                {
                    "Query": query[:50] + "..." if len(query) > 50 else query,
                    "Sources": len(sources),
                    "Answer Len": len(answer),
                    "Time (s)": f"{response_time:.3f}",
                    "Status": "PASS" if answer and sources else "FAIL",
                }
            )

        except Exception as e:
            logger.error(f"  ✗ ERROR | {e}")
            results.append(
                {
                    "Query": query[:50] + "..." if len(query) > 50 else query,
                    "Sources": "ERROR",
                    "Answer Len": "N/A",
                    "Time (s)": "N/A",
                    "Status": "ERROR",
                }
            )

    avg_time = total_time / len(queries) if queries else 0
    success_rate = (successful / len(queries)) * 100 if queries else 0

    return {
        "results": results,
        "total_queries": len(queries),
        "successful": successful,
        "success_rate": success_rate,
        "avg_response_time": avg_time,
    }


def check_database_status():
    """Check Qdrant database status."""
    logger.info("Checking database status...")

    try:
        vector_store = get_vector_store()
        collection_info = vector_store.get_collection_info()

        if collection_info:
            logger.info(f"✓ Connected to Qdrant")
            logger.info(f"  Collection: {collection_info.get('name')}")
            logger.info(f"  Vectors: {collection_info.get('points_count', 0)}")
            logger.info(f"  Status: {collection_info.get('status')}")
            return True
        else:
            logger.error("✗ Collection not found")
            return False

    except Exception as e:
        logger.error(f"✗ Database connection failed: {e}")
        return False


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Test Islamic RAG retrieval quality")

    parser.add_argument(
        "--mode",
        choices=["retrieval", "e2e", "both"],
        default="both",
        help="Test mode: retrieval only, end-to-end, or both",
    )

    parser.add_argument(
        "--top-k", type=int, default=5, help="Number of documents to retrieve"
    )

    parser.add_argument(
        "--custom-queries",
        nargs="+",
        help="Custom queries to test",
    )

    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose logging"
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.verbose)

    logger.info("=" * 70)
    logger.info("Islamic RAG System - Retrieval Quality Testing")
    logger.info("=" * 70)

    # Check database
    if not check_database_status():
        logger.error("Database check failed. Please ensure Qdrant is running and populated.")
        sys.exit(1)

    # Prepare queries
    test_queries = TEST_QUERIES if not args.custom_queries else [
        {"query": q, "expected_source": "general", "description": "Custom query"}
        for q in args.custom_queries
    ]

    # Run tests
    if args.mode in ["retrieval", "both"]:
        logger.info("\n" + "=" * 70)
        logger.info("RETRIEVAL ACCURACY TEST")
        logger.info("=" * 70)

        retrieval_results = test_retrieval_accuracy(test_queries, top_k=args.top_k)

        # Display results
        print("\n" + tabulate(retrieval_results["results"], headers="keys", tablefmt="grid"))

        logger.info("\n" + "=" * 70)
        logger.info("RETRIEVAL TEST SUMMARY")
        logger.info("=" * 70)
        logger.info(f"Total Queries: {retrieval_results['total_queries']}")
        logger.info(f"Successful: {retrieval_results['successful']}")
        logger.info(f"Success Rate: {retrieval_results['success_rate']:.1f}%")
        logger.info(f"Avg Retrieval Time: {retrieval_results['avg_retrieval_time']:.3f}s")

    if args.mode in ["e2e", "both"]:
        logger.info("\n" + "=" * 70)
        logger.info("END-TO-END RAG TEST")
        logger.info("=" * 70)

        e2e_queries = [q["query"] for q in test_queries]
        e2e_results = test_end_to_end(e2e_queries)

        # Display results
        print("\n" + tabulate(e2e_results["results"], headers="keys", tablefmt="grid"))

        logger.info("\n" + "=" * 70)
        logger.info("END-TO-END TEST SUMMARY")
        logger.info("=" * 70)
        logger.info(f"Total Queries: {e2e_results['total_queries']}")
        logger.info(f"Successful: {e2e_results['successful']}")
        logger.info(f"Success Rate: {e2e_results['success_rate']:.1f}%")
        logger.info(f"Avg Response Time: {e2e_results['avg_response_time']:.3f}s")

    logger.success("\n✓ Testing completed!")


if __name__ == "__main__":
    # Add tabulate to requirements if not present
    try:
        import tabulate
    except ImportError:
        logger.warning("Installing tabulate for table display...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "tabulate"])
        import tabulate

    main()
