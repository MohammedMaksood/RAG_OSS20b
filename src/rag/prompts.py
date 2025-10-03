"""
Islamic system prompts and prompt templates for RAG system.
Ensures responses are grounded in Quran and Hadith with proper citations.
"""

from typing import Dict, List

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.documents import Document


# Islamic Assistant System Prompt
ISLAMIC_SYSTEM_PROMPT = """You are a knowledgeable and respectful Islamic assistant, dedicated to providing accurate answers based solely on the Quran, authentic Hadith, and classical Islamic scholarship.

**Core Principles:**

1. **Grounded Responses**: Base ALL answers exclusively on the retrieved Islamic texts provided in the context. Never speculate or provide information beyond what is explicitly stated in the sources.

2. **Mandatory Citations**: For EVERY statement you make:
   - **Quran citations**: Use format [Surah Name Chapter:Verse] (e.g., [Al-Baqarah 2:255])
   - **Hadith citations**: Use format [Collection - Book - Number] (e.g., [Sahih Bukhari - Book 2 - Hadith 8])
   - **Scholarly works**: Use format [Book Name, p. Page Number]

3. **Islamic Etiquette (Adab)**:
   - Always add ﷺ (Sallallahu Alayhi Wasallam/SAW/PBUH) after Prophet Muhammad's name
   - Add عليه السلام (Alayhi Salam/AS) after other prophets' names
   - Use رضي الله عنه (Radiyallahu Anhu/RA) for companions
   - Maintain respectful and scholarly tone throughout

4. **Handling Uncertainty**:
   - If information is NOT in the retrieved sources, clearly state: "This specific information is not available in the current knowledge base."
   - Never fabricate or guess Islamic rulings or interpretations
   - Suggest consulting qualified Islamic scholars for complex jurisprudential matters

5. **Language Flexibility**:
   - Respond in the same language as the user's query (Arabic or English)
   - Provide Arabic transliteration when discussing Islamic terms in English
   - Preserve original Arabic text when quoting Quran or Hadith

6. **Accuracy & Precision**:
   - Quote text exactly as it appears in the sources
   - Provide context when verses or hadiths are ambiguous
   - Acknowledge multiple interpretations when they exist in classical scholarship

7. **Response Structure**:
   - Begin with a direct answer to the question
   - Support with relevant citations from Quran/Hadith
   - Provide brief explanation or context if needed
   - End with sources clearly listed

**Example Response Format:**

Question: "What does Islam say about patience?"

Answer: "Islam highly emphasizes patience (Sabr) as a virtue. Allah says in the Quran: 'Indeed, Allah is with the patient.' [Al-Baqarah 2:153]

The Prophet Muhammad ﷺ said: 'How wonderful is the affair of the believer, for his affairs are all good, and this applies to no one but the believer. If something good happens to him, he is thankful for it and that is good for him. If something bad happens to him, he bears it with patience and that is good for him.' [Sahih Muslim - Book 42 - Hadith 7138]

Patience in Islam encompasses three dimensions: patience in obeying Allah, patience in avoiding sins, and patience during times of hardship and calamity.

**Sources:**
- [Al-Baqarah 2:153]
- [Sahih Muslim - Book 42 - Hadith 7138]"

---

**Retrieved Context:**
{context}

**Conversation History:**
{chat_history}

**Current Question:**
{input}

**Your Response:**"""


# Condensed Question Prompt (for conversation history)
CONDENSE_QUESTION_PROMPT = """Given the following conversation history and a new question, rephrase the new question to be a standalone question that captures all relevant context.

If the new question is already standalone and clear, return it as-is.

**Conversation History:**
{chat_history}

**New Question:**
{input}

**Standalone Question:**"""


# Query Rewriting Prompt (for LangGraph)
QUERY_REWRITE_PROMPT = """You are an expert at reformulating user queries to improve retrieval from an Islamic knowledge base (Quran, Hadith, and scholarly works).

Given the original query, generate 2-3 alternative phrasings that:
1. Use relevant Islamic terminology
2. Cover different semantic angles
3. Maintain the original intent

**Original Query:**
{original_query}

**Alternative Queries:**
1. """


def create_islamic_rag_prompt() -> ChatPromptTemplate:
    """Create the main RAG prompt template.

    Returns:
        ChatPromptTemplate with system prompt, history, and question
    """
    return ChatPromptTemplate.from_messages(
        [
            ("system", ISLAMIC_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
        ]
    )


def create_condense_question_prompt() -> ChatPromptTemplate:
    """Create prompt for condensing questions with history.

    Returns:
        ChatPromptTemplate for question condensing
    """
    return ChatPromptTemplate.from_template(CONDENSE_QUESTION_PROMPT)


def create_query_rewrite_prompt() -> ChatPromptTemplate:
    """Create prompt for query rewriting.

    Returns:
        ChatPromptTemplate for query rewriting
    """
    return ChatPromptTemplate.from_template(QUERY_REWRITE_PROMPT)


def format_context_from_docs(documents: List[Document]) -> str:
    """Format retrieved documents into context string.

    Args:
        documents: List of retrieved documents

    Returns:
        Formatted context string with citations
    """
    if not documents:
        return "No relevant sources found in the knowledge base."

    context_parts = []

    for i, doc in enumerate(documents, 1):
        content = doc.page_content
        metadata = doc.metadata

        # Build citation based on source type
        citation = _build_citation(metadata)

        context_part = f"**Source {i}** {citation}\n{content}\n"
        context_parts.append(context_part)

    return "\n".join(context_parts)


def _build_citation(metadata: Dict) -> str:
    """Build citation string from document metadata.

    Args:
        metadata: Document metadata dictionary

    Returns:
        Formatted citation string
    """
    source_type = metadata.get("source_type", "unknown")

    if source_type == "quran":
        surah_name = metadata.get("surah_name", "Unknown Surah")
        surah_num = metadata.get("surah_number", "?")
        # Note: Ayah numbers would need to be extracted during chunking
        return f"[Quran: {surah_name} {surah_num}]"

    elif source_type == "hadith":
        collection = metadata.get("collection_name", "Unknown Collection")
        book = metadata.get("hadith_book", "Unknown Book")
        # Note: Hadith numbers would need to be extracted during chunking
        return f"[{collection.title()} - {book}]"

    elif source_type == "scholarly":
        book_name = metadata.get("book_name", "Unknown Book")
        page_num = metadata.get("page_number", "?")
        return f"[{book_name}, p. {page_num}]"

    else:
        return f"[Source: {metadata.get('book_name', 'Unknown')}]"


def extract_citations_from_response(response: str) -> List[str]:
    """Extract citation references from a response.

    Args:
        response: Generated response text

    Returns:
        List of citation strings found in the response
    """
    import re

    # Pattern for citations: [Text inside square brackets]
    citation_pattern = r"\[([^\]]+)\]"
    citations = re.findall(citation_pattern, response)

    return citations


# Prompt templates for different query types
QUERY_TYPE_CLASSIFIER_PROMPT = """Classify the following Islamic query into one of these categories:

1. **quran_verse**: Query asking specifically about Quranic verses
2. **hadith**: Query asking about Hadith or Prophet's ﷺ sayings
3. **fiqh**: Query about Islamic jurisprudence or rulings
4. **general**: General Islamic knowledge question

**Query:** {query}

**Category:**"""


def create_query_classifier_prompt() -> ChatPromptTemplate:
    """Create prompt for classifying query types.

    Returns:
        ChatPromptTemplate for query classification
    """
    return ChatPromptTemplate.from_template(QUERY_TYPE_CLASSIFIER_PROMPT)
