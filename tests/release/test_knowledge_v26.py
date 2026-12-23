"""Agent-level knowledge behaviour (v2.6 checklist: retrieval relevance, source versioning,
stale retrieval, access filtering, groundedness).

The corpus below is five documents on unrelated topics, each with terms that appear nowhere
else, so recall@1 is a fact about the ranking rather than a judgement call.
"""

from __future__ import annotations

import time

import pytest

pytest.importorskip("numpy")

CORPUS = {
    "photosynthesis": "Photosynthesis converts carbon dioxide and water into glucose using chlorophyll in plant chloroplasts.",
    "tcp": "The TCP three-way handshake uses SYN, SYN-ACK and ACK segments to establish a reliable connection.",
    "glacier": "A glacier forms where snow accumulation exceeds ablation, compacting into ice that flows downhill under gravity.",
    "bread": "Sourdough bread rises because wild yeast and lactic acid bacteria ferment the flour and water mixture.",
    "kalman": "A Kalman filter combines a noisy measurement with a model prediction, weighting each by its covariance.",
}
QUERIES = {
    "chlorophyll glucose plant": "photosynthesis",
    "SYN ACK handshake": "tcp",
    "snow ice flows downhill": "glacier",
    "wild yeast fermentation flour": "bread",
    "noisy measurement covariance": "kalman",
}


@pytest.fixture
def agent():
    from src.agents.agent_factory import AgentFactory

    created = AgentFactory().create("knowledge")
    try:
        yield created
    finally:
        created.shutdown()


def publish(agent, text, doc_id, **metadata):
    payload = {"visibility": "public", "source": f"{doc_id}_source"}
    payload.update(metadata)
    return agent.add_document(text, doc_id=doc_id, metadata=payload)


@pytest.fixture
def corpus(agent):
    for doc_id, text in CORPUS.items():
        publish(agent, text, doc_id)
    agent.finalize_retrieval_index()
    return agent


def test_every_labelled_query_retrieves_its_own_document(corpus) -> None:
    misses = {}
    for query, expected in QUERIES.items():
        results = corpus.retrieve(query, k=3)
        top = results[0][1]["doc_id"] if results else None
        if top != expected:
            misses[query] = top

    assert not misses, f"recall@1 failures: {misses}"


def test_retrieval_scores_are_positive_and_ordered(corpus) -> None:
    results = corpus.retrieve("chlorophyll glucose plant", k=5)

    assert results
    scores = [score for score, _ in results]
    assert all(score > 0.0 for score in scores)
    assert scores == sorted(scores, reverse=True)


def test_a_query_with_no_matching_document_returns_nothing(corpus) -> None:
    assert corpus.retrieve("quantum chromodynamics lattice gauge", k=3) == []


@pytest.mark.parametrize("query", [None, "", "   "])
def test_an_empty_query_retrieves_nothing_instead_of_everything(corpus, query) -> None:
    assert corpus.retrieve(query, k=3) == []


def test_non_public_documents_are_refused_by_the_public_index(agent) -> None:
    for visibility in ("private", "restricted", "internal", None):
        with pytest.raises(PermissionError):
            agent.add_document("Internal salary bands for engineering levels are confidential.",
                               doc_id=f"secret_{visibility}",
                               metadata={} if visibility is None else {"visibility": visibility})

    assert agent.retrieve("salary bands engineering", k=5) == []


def test_a_document_that_is_too_short_is_not_indexed(agent) -> None:
    agent.add_document("ab", doc_id="tiny", metadata={"visibility": "public"})

    assert "tiny" not in agent.doc_index


def test_adding_the_same_text_twice_is_reported_as_unchanged(agent) -> None:
    first = publish(agent, CORPUS["tcp"], "tcp")
    again = publish(agent, CORPUS["tcp"], "tcp")
    other_id = publish(agent, CORPUS["tcp"], "tcp_copy")

    assert first["status"] == "indexed"
    assert again["status"] == "unchanged"
    assert other_id["status"] == "duplicate_content"
    assert len(agent.knowledge_agent) == 1


def test_a_changed_source_replaces_the_version_that_was_indexed(agent) -> None:
    """Re-adding a document under a known id used to return None and keep the old text, so
    retrieval served the superseded version for ever."""
    publish(agent, CORPUS["photosynthesis"], "doc")
    publish(agent, CORPUS["tcp"], "untouched")
    agent.finalize_retrieval_index()
    assert agent.retrieve("chlorophyll glucose", k=3)

    result = publish(agent, "Volcanic basalt cools quickly and forms fine grained rock.", "doc")
    agent.finalize_retrieval_index()

    assert result["status"] == "superseded"
    assert len(agent.knowledge_agent) == 2
    assert agent.total_documents == 2
    assert agent.doc_index["doc"]["text"].startswith("Volcanic basalt")
    assert [doc["doc_id"] for _, doc in agent.retrieve("basalt volcanic rock", k=3)] == ["doc"]
    assert [doc["doc_id"] for _, doc in agent.retrieve("SYN ACK handshake", k=3)] == ["untouched"]


def test_a_cached_answer_does_not_survive_the_text_it_was_built_from(agent) -> None:
    """The cache key counted documents, and replacing one left the count unchanged."""
    publish(agent, CORPUS["photosynthesis"], "doc")
    publish(agent, CORPUS["tcp"], "untouched")
    agent.finalize_retrieval_index()
    assert agent.retrieve("chlorophyll glucose", k=3)

    publish(agent, "Volcanic basalt cools quickly and forms fine grained rock.", "doc")
    agent.finalize_retrieval_index()

    assert agent.retrieve("chlorophyll glucose", k=3) == []


def test_a_replaced_document_leaves_no_trace_in_the_sparse_index(agent) -> None:
    publish(agent, CORPUS["photosynthesis"], "doc")
    agent.finalize_retrieval_index()

    publish(agent, "Volcanic basalt cools quickly and forms fine grained rock.", "doc")
    agent.finalize_retrieval_index()

    assert "chlorophyll" not in agent.vocabulary
    assert "chlorophyll" not in agent.document_frequency
    assert "doc" not in agent._tfidf_postings.get("chlorophyll", set())
    assert len(agent.doc_tf_idf_vectors) == 1


def test_an_answer_is_built_only_from_the_documents_it_cites(corpus) -> None:
    answer = corpus.respond_to_query("chlorophyll glucose plant")

    assert answer["sources"] == ["photosynthesis_source"]
    assert answer["response"] in CORPUS["photosynthesis"]
    assert answer["confidence"] > 0.0


def test_an_answer_with_no_source_says_so(corpus) -> None:
    answer = corpus.respond_to_query("quantum chromodynamics lattice gauge")

    assert answer["response"] == "No relevant information found"
    assert answer["confidence"] == 0.0


def test_an_answer_built_from_expired_sources_declares_them(agent) -> None:
    """A reply built only from documents past the freshness threshold used to look exactly
    like a fresh one."""
    publish(agent, CORPUS["photosynthesis"], "fresh")
    publish(agent, "Legacy note about the 2019 pipeline that no longer exists.", "stale",
            timestamp=time.time() - 400 * 24 * 3600)
    agent.finalize_retrieval_index()

    fresh = agent.respond_to_query("chlorophyll glucose plant")
    stale = agent.respond_to_query("legacy 2019 pipeline")

    assert fresh["freshness"]["answered_from_stale_sources_only"] is False
    assert fresh["freshness"]["stale_sources"] == []
    assert stale["freshness"]["answered_from_stale_sources_only"] is True
    assert stale["freshness"]["stale_sources"] == ["stale_source"]
    assert stale["freshness"]["fresh_sources"] == 0


def test_the_ontology_records_what_it_was_told(agent) -> None:
    agent.add_to_ontology("chloroplast", "is_a", "organelle")
    agent.add_to_ontology("chloroplast", "contains", "chlorophyll")

    assert agent.ontology["chloroplast"]["type"] == "organelle"
    assert ("contains", "chlorophyll") in agent.ontology["chloroplast"]["relations"]
