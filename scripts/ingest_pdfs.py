"""
Script to ingest PDF documents into Qdrant Cloud.
Processes PDFs from data/pdfs directory and uploads to vector database.
"""

import argparse
import sys
from pathlib import Path

from loguru import logger

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.pdf_processor import IslamicTextProcessor
from src.ingestion.vectorize import get_vector_store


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


def ingest_pdfs(
    pdf_path: Path,
    recreate_collection: bool = False,
    batch_size: int = 100,
    recursive: bool = True,
):
    """Ingest PDFs from a directory into Qdrant.

    Args:
        pdf_path: Path to PDF file or directory
        recreate_collection: Whether to recreate the Qdrant collection
        batch_size: Batch size for uploading
        recursive: Whether to recursively process subdirectories
    """
    try:
        # Initialize components
        logger.info("Initializing PDF processor and vector store...")
        processor = IslamicTextProcessor()
        vector_store = get_vector_store()

        # Create or recreate collection
        if recreate_collection:
            logger.warning("Recreating Qdrant collection...")
            vector_store.create_collection(recreate=True)
        else:
            vector_store.create_collection(recreate=False)

        # Check collection info
        collection_info = vector_store.get_collection_info()
        logger.info(f"Collection: {collection_info}")

        # Process PDFs
        if pdf_path.is_file():
            # Single PDF file
            logger.info(f"Processing single PDF: {pdf_path}")
            chunks = processor.process_pdf(pdf_path)

            # Upload chunks
            logger.info(f"Uploading {len(chunks)} chunks...")
            uploaded = vector_store.upload_chunks(chunks, batch_size=batch_size)
            logger.success(f"Successfully uploaded {uploaded} chunks")

        elif pdf_path.is_dir():
            # Directory of PDFs
            logger.info(f"Processing directory: {pdf_path}")
            pdf_results = processor.process_directory(pdf_path, recursive=recursive)

            if not pdf_results:
                logger.warning("No PDFs found to process")
                return

            # Upload results
            logger.info(f"Uploading chunks from {len(pdf_results)} PDFs...")
            upload_stats = vector_store.upload_from_pdf_results(
                pdf_results, batch_size=batch_size
            )

            # Display statistics
            logger.info("\n" + "=" * 60)
            logger.info("Upload Statistics:")
            logger.info("=" * 60)

            total_uploaded = 0
            for pdf_name, count in upload_stats.items():
                logger.info(f"  {pdf_name}: {count} chunks")
                total_uploaded += count

            logger.info("=" * 60)
            logger.success(f"Total: {total_uploaded} chunks uploaded")

            # Final collection info
            final_info = vector_store.get_collection_info()
            logger.info(f"\nFinal collection size: {final_info.get('points_count', 0)} vectors")

        else:
            logger.error(f"Invalid path: {pdf_path}")
            return

        logger.success("✓ Ingestion completed successfully!")

    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Ingest Islamic text PDFs into Qdrant Cloud"
    )

    parser.add_argument(
        "path",
        type=str,
        nargs="?",
        default="data/pdfs",
        help="Path to PDF file or directory (default: data/pdfs)",
    )

    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recreate the Qdrant collection (deletes existing data)",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Batch size for uploading (default: 100)",
    )

    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Don't process subdirectories recursively",
    )

    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose logging"
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.verbose)

    # Convert path
    pdf_path = Path(args.path)

    if not pdf_path.exists():
        logger.error(f"Path does not exist: {pdf_path}")
        sys.exit(1)

    # Confirm recreation if requested
    if args.recreate:
        logger.warning("⚠️  WARNING: This will delete all existing data in the collection!")
        response = input("Are you sure you want to recreate the collection? (yes/no): ")
        if response.lower() != "yes":
            logger.info("Operation cancelled")
            sys.exit(0)

    # Run ingestion
    try:
        ingest_pdfs(
            pdf_path=pdf_path,
            recreate_collection=args.recreate,
            batch_size=args.batch_size,
            recursive=not args.no_recursive,
        )
    except Exception as e:
        logger.error(f"Script failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
