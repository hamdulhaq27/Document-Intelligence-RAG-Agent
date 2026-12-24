"""Tests for the Answerer in app/answering.py.

The embedder and the language model are fakes, so nothing is downloaded and no
network is used. The vector store is real, with hand-made vectors.
"""

import groq
import httpx
import numpy as np
import pytest
from langchain_core.messages import AIMessage

from app.answering import Answerer, AnswerServiceError, InvalidQuestionError
from app.chunking import Chunk
from app.vector_store import VectorStore

EAST = [1.0, 0.0]
FOUR_FIFTHS = [0.8, 0.6]  # similarity 0.8 with EAST
NORTH = [0.0, 1.0]  # similarity 0.0 with EAST


class FakeEmbedder:
    def embed_query(self, question):
        return np.array(EAST, dtype=np.float32)


class FakeLLM:
    """Returns a fixed reply, or raises a fixed error. Remembers what it was sent."""

    def __init__(self, reply="Refunds take 14 days [S1].", finish_reason="stop", error=None):
        self.reply, self.finish_reason, self.error = reply, finish_reason, error
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return AIMessage(
            content=self.reply, response_metadata={"finish_reason": self.finish_reason}
        )


@pytest.fixture
def store(tmp_path):
    store = VectorStore(tmp_path, "model-a")
    chunks = [
        Chunk(0, "Refunds take 14 days.", 3, 3),
        Chunk(1, "Shipping takes 5 days.", 4, 5),
        Chunk(2, "Our cat is called Mo.", 9, 9),
    ]
    vectors = np.array([EAST, FOUR_FIFTHS, NORTH], dtype=np.float32)
    store.add_chunks("doc1", "policy.pdf", chunks, vectors)
    return store


def make_answerer(store, llm, min_similarity=0.5, max_question_chars=200):
    return Answerer(FakeEmbedder(), store, llm, 5, min_similarity, max_question_chars)


def http_error(cls, status):
    request = httpx.Request("POST", "https://api.groq.com/x")
    response = httpx.Response(status, request=request, text="secret document text")
    return cls("provider message", response=response, body=None)


# ---------- the normal path ----------


def test_a_good_question_gets_a_cited_answer(store):
    llm = FakeLLM("Refunds take 14 days [S1].")

    answer = make_answerer(store, llm).ask("How long do refunds take?")

    assert answer.status == "answered"
    assert answer.citations[0].filename == "policy.pdf"
    assert answer.citations[0].chunk_id.endswith("-0")
    assert (answer.citations[0].page_start, answer.citations[0].page_end) == (3, 3)
    assert len(llm.calls) == 1


def test_only_chunks_above_the_cutoff_are_sent_to_the_model(store):
    llm = FakeLLM()

    make_answerer(store, llm, min_similarity=0.5).ask("question")

    sent = llm.calls[0][1].content
    assert "Refunds take 14 days." in sent
    assert "Shipping takes 5 days." in sent
    assert "Our cat is called Mo." not in sent  # similarity 0.0, below the cutoff


def test_the_best_chunk_is_labelled_s1(store):
    llm = FakeLLM("Shipping [S2].")

    answer = make_answerer(store, llm).ask("question")

    assert "[[SOURCE S1]]\nRefunds take 14 days." in llm.calls[0][1].content
    assert answer.citations[0].chunk_id.endswith("-1")  # S2 is the second-best chunk


def test_every_retrieved_chunk_is_kept_for_inspection(store):
    answer = make_answerer(store, FakeLLM()).ask("question")

    assert len(answer.candidates) == 3  # includes the weak one the model never saw


# ---------- Gate A and Gate B ----------


def test_when_nothing_is_similar_enough_the_model_is_never_called(store):
    llm = FakeLLM()

    answer = make_answerer(store, llm, min_similarity=1.01).ask("question")

    assert answer.status == "insufficient_evidence"
    assert answer.reason == "no_similar_chunks"
    assert llm.calls == []
    assert len(answer.candidates) == 3


def test_when_the_model_declines_we_say_so(store):
    answer = make_answerer(store, FakeLLM("NOT_ENOUGH_EVIDENCE")).ask("question")

    assert answer.status == "insufficient_evidence"
    assert answer.reason == "model_declined"
    assert len(answer.candidates) == 3


def test_an_uncited_answer_is_not_shown(store):
    answer = make_answerer(store, FakeLLM("Refunds take 30 days.")).ask("question")

    assert answer.status == "insufficient_evidence"
    assert "30 days" not in answer.text


def test_a_reply_cut_off_by_the_token_limit_is_reported(store):
    llm = FakeLLM("Refunds take [S1]", finish_reason="length")

    answer = make_answerer(store, llm).ask("question")

    assert answer.reason == "answer_cut_off"


def test_the_search_can_be_limited_to_chosen_documents(store):
    llm = FakeLLM()

    answer = make_answerer(store, llm).ask("question", document_ids=["other-doc"])

    assert answer.reason == "no_similar_chunks"
    assert llm.calls == []


# ---------- bad questions ----------


@pytest.mark.parametrize("question", ["", "   ", "\n"])
def test_a_blank_question_is_rejected_before_anything_runs(store, question):
    llm = FakeLLM()

    with pytest.raises(InvalidQuestionError, match="type a question"):
        make_answerer(store, llm).ask(question)

    assert llm.calls == []


def test_a_question_over_the_length_limit_is_rejected(store):
    llm = FakeLLM()

    with pytest.raises(InvalidQuestionError, match="200"):
        make_answerer(store, llm).ask("x" * 201)

    assert llm.calls == []


# ---------- provider errors ----------


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (http_error(groq.AuthenticationError, 401), "bad_key"),
        (http_error(groq.RateLimitError, 429), "rate_limited"),
        (groq.APITimeoutError(request=httpx.Request("POST", "https://api.groq.com/x")), "timeout"),
        (
            groq.APIConnectionError(request=httpx.Request("POST", "https://api.groq.com/x")),
            "unreachable",
        ),
        (http_error(groq.NotFoundError, 404), "provider_error"),
        (http_error(groq.InternalServerError, 500), "provider_error"),
    ],
)
def test_provider_failures_become_friendly_errors(store, error, code):
    with pytest.raises(AnswerServiceError) as raised:
        make_answerer(store, FakeLLM(error=error)).ask("question")

    assert raised.value.code == code
    assert "secret document text" not in raised.value.message
    assert "provider message" not in raised.value.message


def test_the_status_code_is_shown_for_unexpected_errors(store):
    error = http_error(groq.NotFoundError, 404)

    with pytest.raises(AnswerServiceError, match="404"):
        make_answerer(store, FakeLLM(error=error)).ask("question")


def test_the_raw_reply_is_kept_for_debugging_even_when_the_answer_is_discarded(store):
    answer = make_answerer(store, FakeLLM("Refunds take 30 days.")).ask("question")

    assert answer.status == "insufficient_evidence"
    assert answer.raw_reply == "Refunds take 30 days."
    assert "30 days" not in answer.text  # the user-facing text never contains it
