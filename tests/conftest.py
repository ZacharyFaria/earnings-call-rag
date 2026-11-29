"""Shared pytest fixtures for finrag unit and BDD verification tests."""

from __future__ import annotations

import pandas as pd
import pytest

from src.rag.retrieval import Document, embed_text_bge_local


@pytest.fixture
def sample_transcript() -> str:
    """Multi-speaker earnings call transcript with CEO, CFO, and Analyst dialogue."""
    return (
        "CEO: Good afternoon. Enterprise cloud revenue accelerated 24% year-over-year "
        "with record multi-year backlog expansion and strong AI workload adoption.\n"
        "We also launched our sovereign cloud platform across three European regions.\n"
        "CFO: Gross margin expanded 180 basis points to 72.4%, while free cash flow "
        "conversion reached 31% of revenue despite elevated capex investments.\n"
        "Full-year operating margin guidance is raised by 125 basis points.\n"
        "Q&A Session\n"
        "Analyst: Can you quantify the supply chain lead times on next-generation GPUs "
        "and whether capex moderates in Q4?\n"
        "CFO: Server lead times normalized from 28 weeks to 14 weeks, and unit depreciation "
        "remains fully aligned with four-year committed enterprise contracts."
    )


@pytest.fixture
def sample_documents() -> list[Document]:
    """Corpus of 6 speaker-attributed Document objects with unit-norm embeddings."""
    return [
        Document(
            chunk_id="doc_1",
            speaker="CFO",
            metadata_tag="Speaker: CFO",
            section="Q&A",
            text="We expanded our macroeconomic hedging program across EUR and JPY swaps to protect Q4 gross margin.",
            embedding=embed_text_bge_local(
                "We expanded our macroeconomic hedging program across EUR and JPY swaps to protect Q4 gross margin."
            ),
        ),
        Document(
            chunk_id="doc_2",
            speaker="CFO",
            metadata_tag="Speaker: CFO",
            section="Q&A",
            text="Regarding macroeconomic hedging and interest rate collars, our treasury desk locked in fixed-rate swaps.",
            embedding=embed_text_bge_local(
                "Regarding macroeconomic hedging and interest rate collars, our treasury desk locked in fixed-rate swaps."
            ),
        ),
        Document(
            chunk_id="doc_3",
            speaker="CEO",
            metadata_tag="Speaker: CEO",
            section="Prepared Remarks",
            text="Enterprise demand remains strong with record pipeline bookings and macroeconomic hedging discipline.",
            embedding=embed_text_bge_local(
                "Enterprise demand remains strong with record pipeline bookings and macroeconomic hedging discipline."
            ),
        ),
        Document(
            chunk_id="doc_4",
            speaker="CFO",
            metadata_tag="Speaker: CFO",
            section="Q&A",
            text="Our forward guidance incorporates a 60 bps margin compression buffer for macroeconomic hedging costs.",
            embedding=embed_text_bge_local(
                "Our forward guidance incorporates a 60 bps margin compression buffer for macroeconomic hedging costs."
            ),
        ),
        Document(
            chunk_id="doc_5",
            speaker="CEO",
            metadata_tag="Speaker: CEO",
            section="Q&A",
            text="Our CFO has outlined disciplined capex and macroeconomic hedging guardrails for next quarter.",
            embedding=embed_text_bge_local(
                "Our CFO has outlined disciplined capex and macroeconomic hedging guardrails for next quarter."
            ),
        ),
        Document(
            chunk_id="doc_6",
            speaker="CEO",
            metadata_tag="Speaker: CEO",
            section="Prepared Remarks",
            text="We opened two new regional fulfillment centers and increased R&D headcount by 8% year over year.",
            embedding=embed_text_bge_local(
                "We opened two new regional fulfillment centers and increased R&D headcount by 8% year over year."
            ),
        ),
    ]


@pytest.fixture
def business_dates() -> pd.DatetimeIndex:
    """240 business days for CPCV purged split testing."""
    return pd.bdate_range("2025-01-02", periods=240)
