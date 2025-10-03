"""
PDF processing and intelligent chunking for Islamic texts.
Preserves ayah and hadith boundaries while extracting metadata.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import arabic_reshaper
from bidi.algorithm import get_display
from loguru import logger
from pypdf import PdfReader

from src.utils.config import get_config


@dataclass
class TextChunk:
    """Represents a chunk of text with metadata."""

    content: str
    metadata: Dict[str, any]
    page_number: int
    chunk_index: int


@dataclass
class DocumentMetadata:
    """Metadata extracted from Islamic text documents."""

    source_type: str  # quran, hadith, scholarly
    book_name: str
    language: str  # arabic, english, bilingual
    collection_name: Optional[str] = None  # For hadith (Bukhari, Muslim, etc.)
    surah_number: Optional[int] = None  # For Quran
    surah_name: Optional[str] = None  # For Quran
    hadith_book: Optional[str] = None  # For hadith (Book of Faith, etc.)
    author: Optional[str] = None
    total_pages: Optional[int] = None


class IslamicTextProcessor:
    """Processor for Islamic PDF documents with intelligent chunking."""

    def __init__(self):
        """Initialize the text processor."""
        self.config = get_config()
        self.chunk_size = self.config.settings.chunk_size
        self.chunk_overlap = self.config.settings.chunk_overlap

        # Regex patterns for Islamic text detection
        self.arabic_pattern = re.compile(r"[\u0600-\u06FF]+")
        self.ayah_pattern = re.compile(
            r"[\u06DD\u06DE]"  # Arabic end of ayah markers
            r"|﴾[0-9]+﴿"  # Ayah numbers in ornate brackets
            r"|\([0-9]+:[0-9]+\)"  # (Surah:Ayah) format
        )
        self.hadith_markers = [
            "حدثنا",
            "أخبرنا",
            "حدثني",
            "أخبرني",
            "Narrated",
            "Reported",
            "It was narrated",
            "It is reported",
        ]

        # Surah names mapping (abbreviated)
        self.surah_names = {
            1: "Al-Fatihah",
            2: "Al-Baqarah",
            3: "Ali 'Imran",
            4: "An-Nisa",
            5: "Al-Ma'idah",
            # Add more as needed
        }

    def detect_language(self, text: str) -> str:
        """Detect if text is Arabic, English, or bilingual.

        Args:
            text: Input text to analyze

        Returns:
            Language identifier: 'arabic', 'english', or 'bilingual'
        """
        arabic_chars = len(self.arabic_pattern.findall(text))
        english_chars = len(re.findall(r"[a-zA-Z]", text))

        total_chars = arabic_chars + english_chars
        if total_chars == 0:
            return "unknown"

        arabic_ratio = arabic_chars / total_chars

        if arabic_ratio > 0.7:
            return "arabic"
        elif arabic_ratio < 0.3:
            return "english"
        else:
            return "bilingual"

    def extract_metadata_from_path(self, pdf_path: Path) -> DocumentMetadata:
        """Extract metadata from file path structure.

        Expected structure:
        - data/pdfs/quran/*.pdf
        - data/pdfs/hadith/bukhari/*.pdf
        - data/pdfs/scholarly_works/*.pdf

        Args:
            pdf_path: Path to PDF file

        Returns:
            DocumentMetadata object
        """
        parts = pdf_path.parts
        filename = pdf_path.stem

        # Determine source type from path
        if "quran" in parts:
            source_type = "quran"
            collection_name = None
        elif "hadith" in parts:
            source_type = "hadith"
            # Extract collection from path (e.g., bukhari, muslim)
            hadith_index = parts.index("hadith")
            collection_name = (
                parts[hadith_index + 1] if hadith_index + 1 < len(parts) else "unknown"
            )
        else:
            source_type = "scholarly"
            collection_name = None

        return DocumentMetadata(
            source_type=source_type,
            book_name=filename,
            language="unknown",  # Will be detected from content
            collection_name=collection_name,
        )

    def extract_surah_info(self, text: str) -> Tuple[Optional[int], Optional[str]]:
        """Extract surah number and name from text.

        Args:
            text: Text containing potential surah information

        Returns:
            Tuple of (surah_number, surah_name)
        """
        # Pattern for "Surah 2: Al-Baqarah" or "سورة البقرة"
        surah_pattern = r"Surah\s+(\d+)[:\s]+([A-Za-z\-\s']+)"
        match = re.search(surah_pattern, text, re.IGNORECASE)

        if match:
            surah_num = int(match.group(1))
            surah_name = match.group(2).strip()
            return surah_num, surah_name

        # Check for Arabic surah names
        arabic_surah_pattern = r"سورة\s+([\u0600-\u06FF\s]+)"
        arabic_match = re.search(arabic_surah_pattern, text)
        if arabic_match:
            surah_name = arabic_match.group(1).strip()
            return None, surah_name

        return None, None

    def find_chunk_boundaries(
        self, text: str, metadata: DocumentMetadata
    ) -> List[int]:
        """Find natural boundaries for chunking based on text type.

        Args:
            text: Text to chunk
            metadata: Document metadata

        Returns:
            List of character positions for chunk boundaries
        """
        boundaries = [0]

        if metadata.source_type == "quran":
            # Split at ayah boundaries
            for match in self.ayah_pattern.finditer(text):
                pos = match.end()
                if pos - boundaries[-1] >= self.chunk_size // 2:
                    boundaries.append(pos)

        elif metadata.source_type == "hadith":
            # Split at hadith narrator markers
            for marker in self.hadith_markers:
                pattern = re.compile(rf"\b{re.escape(marker)}\b", re.IGNORECASE)
                for match in pattern.finditer(text):
                    pos = match.start()
                    if pos - boundaries[-1] >= self.chunk_size // 2:
                        boundaries.append(pos)

        # Add paragraph boundaries as fallback
        paragraph_pattern = r"\n\s*\n"
        for match in re.finditer(paragraph_pattern, text):
            pos = match.end()
            if pos not in boundaries and pos - boundaries[-1] >= self.chunk_size // 2:
                boundaries.append(pos)

        boundaries.append(len(text))
        return sorted(set(boundaries))

    def chunk_text(
        self, text: str, metadata: DocumentMetadata, page_number: int
    ) -> List[TextChunk]:
        """Intelligently chunk text while preserving Islamic text boundaries.

        Args:
            text: Text to chunk
            metadata: Document metadata
            page_number: Page number in PDF

        Returns:
            List of TextChunk objects
        """
        if not text.strip():
            return []

        chunks = []
        boundaries = self.find_chunk_boundaries(text, metadata)

        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i + 1]

            # Extract chunk with overlap
            chunk_start = max(0, start - self.chunk_overlap if i > 0 else start)
            chunk_end = min(len(text), end)

            chunk_text = text[chunk_start:chunk_end].strip()

            if len(chunk_text) < 50:  # Skip very short chunks
                continue

            # Extract ayah/hadith references from chunk
            chunk_metadata = metadata.__dict__.copy()
            chunk_metadata["page_number"] = page_number
            chunk_metadata["char_start"] = chunk_start
            chunk_metadata["char_end"] = chunk_end

            # Detect surah info if Quran
            if metadata.source_type == "quran":
                surah_num, surah_name = self.extract_surah_info(chunk_text)
                if surah_num:
                    chunk_metadata["surah_number"] = surah_num
                if surah_name:
                    chunk_metadata["surah_name"] = surah_name

            chunks.append(
                TextChunk(
                    content=chunk_text,
                    metadata=chunk_metadata,
                    page_number=page_number,
                    chunk_index=i,
                )
            )

        return chunks

    def process_pdf(self, pdf_path: Path) -> List[TextChunk]:
        """Process a PDF file and extract chunks with metadata.

        Args:
            pdf_path: Path to PDF file

        Returns:
            List of TextChunk objects

        Raises:
            FileNotFoundError: If PDF file doesn't exist
            Exception: If PDF processing fails
        """
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        logger.info(f"Processing PDF: {pdf_path.name}")

        try:
            # Extract base metadata from path
            metadata = self.extract_metadata_from_path(pdf_path)

            # Read PDF
            reader = PdfReader(str(pdf_path))
            metadata.total_pages = len(reader.pages)

            all_chunks = []

            # Process each page
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text()

                if not text or not text.strip():
                    logger.warning(f"Empty page {page_num} in {pdf_path.name}")
                    continue

                # Detect language from first page
                if page_num == 1:
                    metadata.language = self.detect_language(text)

                # Chunk the page text
                page_chunks = self.chunk_text(text, metadata, page_num)
                all_chunks.extend(page_chunks)

            logger.info(
                f"Extracted {len(all_chunks)} chunks from {pdf_path.name} "
                f"({metadata.total_pages} pages)"
            )

            return all_chunks

        except Exception as e:
            logger.error(f"Failed to process PDF {pdf_path}: {e}")
            raise

    def process_directory(
        self, directory_path: Path, recursive: bool = True
    ) -> Dict[str, List[TextChunk]]:
        """Process all PDFs in a directory.

        Args:
            directory_path: Path to directory containing PDFs
            recursive: Whether to process subdirectories

        Returns:
            Dictionary mapping PDF filenames to their chunks
        """
        if not directory_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")

        pattern = "**/*.pdf" if recursive else "*.pdf"
        pdf_files = list(directory_path.glob(pattern))

        if not pdf_files:
            logger.warning(f"No PDF files found in {directory_path}")
            return {}

        logger.info(f"Found {len(pdf_files)} PDF files to process")

        results = {}
        for pdf_file in pdf_files:
            try:
                chunks = self.process_pdf(pdf_file)
                results[pdf_file.name] = chunks
            except Exception as e:
                logger.error(f"Failed to process {pdf_file.name}: {e}")
                continue

        return results


def process_pdf_file(pdf_path: str) -> List[TextChunk]:
    """Convenience function to process a single PDF file.

    Args:
        pdf_path: Path to PDF file (string)

    Returns:
        List of TextChunk objects
    """
    processor = IslamicTextProcessor()
    return processor.process_pdf(Path(pdf_path))


def process_pdf_directory(directory_path: str, recursive: bool = True) -> Dict[str, List[TextChunk]]:
    """Convenience function to process all PDFs in a directory.

    Args:
        directory_path: Path to directory (string)
        recursive: Whether to process subdirectories

    Returns:
        Dictionary mapping PDF filenames to their chunks
    """
    processor = IslamicTextProcessor()
    return processor.process_directory(Path(directory_path), recursive=recursive)
