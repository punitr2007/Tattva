"""Canonical ScriptureRecord schema shared across all parsers and validators."""

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ScriptureRecord(BaseModel):
    record_id: str = Field(..., min_length=3)
    book_id: str = Field(..., min_length=1)
    work_group_id: str
    book_title: str
    tradition: str = "Santmat"
    author: str
    commentator: str
    translator: Optional[str] = None
    edition: str = "MMD"
    status: Literal["primary", "variant_edition"] = "primary"
    language: Literal["hi", "en", "bn"] = "hi"
    record_type: Literal["hymn", "prose_section", "qa"] = "prose_section"
    section: str = ""
    hymn_number: Optional[str] = None
    title: str = ""
    parent_discourse_id: Optional[str] = None
    chunk_index: Optional[int] = None
    verse_text: str = ""
    glossary: Dict[str, str] = Field(default_factory=dict)
    commentary: str = ""
    printed_pages: List[str] = Field(..., min_length=1)
    pdf_pages: List[int] = Field(..., min_length=1)
    source_file: str
    source_file_hash: str = Field(..., pattern=r"^sha256:[0-9a-f]{64}$")
