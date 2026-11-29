"""Unit and BDD tests for REQ-DATA-001, REQ-DATA-002, REQ-RAG-001, and REQ-RAG-002."""

from __future__ import annotations

from datetime import datetime

import pytest

from src.ingestion.alignment import (
    LookAheadBiasError,
    align_timestamp,
    validate_tradable_timestamp,
)
from src.ingestion.edgar_client import (
    Response,
    fetch_filing_with_retry,
)
from src.rag.chunking import split_by_speaker
from src.rag.retrieval import (
    Document,
    embed_text_bge_local,
    get_top_k_chunks,
)


def test_req_data_001_t_plus_1_timestamp_alignment() -> None:
    """REQ-DATA-001: Transcript published on 2026-10-13 14:00:00 aligns strictly to 2026-10-14 16:00:00."""
    publish_dt = datetime(2026, 10, 13, 14, 0, 0)
    tradable_dt = align_timestamp(publish_dt)
    assert tradable_dt == datetime(2026, 10, 14, 16, 0, 0)
    validate_tradable_timestamp(publish_dt, tradable_dt)


def test_req_data_001_friday_and_lookahead_guard() -> None:
    """REQ-DATA-001: Friday earnings call rolls to Monday 16:00:00; same-day close raises LookAheadBiasError."""
    friday_dt = datetime(2026, 10, 16, 16, 30, 0)
    monday_close = align_timestamp(friday_dt)
    assert monday_close == datetime(2026, 10, 19, 16, 0, 0)

    with pytest.raises(LookAheadBiasError):
        align_timestamp(
            datetime(2026, 10, 13, 14, 0, 0),
            proposed_tradable_datetime=datetime(2026, 10, 13, 16, 0, 0),
        )


def test_req_data_002_edgar_rate_limit_exponential_backoff() -> None:
    """REQ-DATA-002: HTTP 429 triggers exponential backoff (1s, 2s, 4s, 8s, 16s) for up to 5 retries."""
    recorded_sleeps: list[float] = []
    call_count = 0

    def mock_http_429_then_200(url: str, headers: dict[str, str]) -> Response:
        nonlocal call_count
        call_count += 1
        if call_count <= 3:
            return Response(status_code=429, text="Rate Limit Exceeded", url=url, headers=headers)
        return Response(status_code=200, text="SEC 8-K Item 2.02 Transcript", url=url, headers=headers)

    resp = fetch_filing_with_retry(
        "https://www.sec.gov/Archives/edgar/data/0000320193/8k.txt",
        retries=5,
        user_agent="FinRAGQuantResearch/1.0 (quant.research@institutional-alpha.org)",
        request_fn=mock_http_429_then_200,
        sleep_fn=lambda s: recorded_sleeps.append(s),
    )
    assert resp.status_code == 200
    assert recorded_sleeps == [1.0, 2.0, 4.0]

    # Exhausting all 5 retries records [1, 2, 4, 8, 16] and raises RuntimeError
    exhausted_sleeps: list[float] = []
    with pytest.raises(RuntimeError, match="exhausted"):
        fetch_filing_with_retry(
            "https://www.sec.gov/Archives/edgar/data/0000320193/8k.txt",
            retries=5,
            user_agent="FinRAGQuantResearch/1.0 (quant.research@institutional-alpha.org)",
            request_fn=lambda u, h: Response(status_code=429, text="Too Many Requests", url=u, headers=h),
            sleep_fn=lambda s: exhausted_sleeps.append(s),
        )
    assert exhausted_sleeps == [1.0, 2.0, 4.0, 8.0, 16.0]

    with pytest.raises(PermissionError):
        fetch_filing_with_retry("https://www.sec.gov/Archives/edgar/data/8k.txt", user_agent="python-requests")


def test_req_rag_001_speaker_role_chunking(sample_transcript: str) -> None:
    """REQ-RAG-001: Split raw transcript by speaker without ever combining CEO and CFO dialogue."""
    chunks = split_by_speaker(sample_transcript)
    assert len(chunks) == 4
    assert [c["speaker"] for c in chunks] == ["CEO", "CFO", "Analyst", "CFO"]
    assert [c["metadata_tag"] for c in chunks] == [
        "Speaker: CEO",
        "Speaker: CFO",
        "Speaker: Analyst",
        "Speaker: CFO",
    ]
    assert "Enterprise cloud revenue" in chunks[0]["text"]
    assert "Gross margin expanded" not in chunks[0]["text"]
    assert "Gross margin expanded" in chunks[1]["text"]
    assert "Enterprise cloud revenue" not in chunks[1]["text"]


def test_req_rag_002_dense_retrieval_top_k_and_distance_threshold(
    sample_documents: list[Document],
) -> None:
    """REQ-RAG-002: Retrieve top 5 chunks ordered by descending cosine similarity and reject distance > 0.85."""
    query_vec = embed_text_bge_local("macroeconomic hedging and forward margin guidance")
    results = get_top_k_chunks(
        query_vec,
        k=5,
        documents=sample_documents,
        max_cosine_distance=0.85,
    )
    assert len(results) == 5
    similarities = [doc.cosine_similarity for doc in results]
    assert similarities == sorted(similarities, reverse=True)
    assert all(doc.cosine_distance <= 0.85 for doc in results)

    # Opposite vectors where cosine distance > 0.85 must trigger guardrail rejection
    opposite_corpus = [
        Document(
            chunk_id=f"opp_{i}",
            text="Opposite vector chunk",
            speaker="CEO",
            metadata_tag="Speaker: CEO",
            embedding=[-1.0, 0.0, 0.0, 0.0],
        )
        for i in range(5)
    ]
    with pytest.raises(ValueError, match="REQ-RAG-002"):
        get_top_k_chunks([1.0, 0.0, 0.0, 0.0], k=5, documents=opposite_corpus, max_cosine_distance=0.85)
