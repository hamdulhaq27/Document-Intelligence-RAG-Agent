"""Tests for streamlit_app.py: what a visitor sees and can do on the page.

Streamlit's AppTest runs the real page without a browser. The embedder and the
language model are fakes, so these tests are fast and never call Groq.
"""

from pathlib import Path

import numpy as np
import pytest
import streamlit as st
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from app import config

PAGE = Path(__file__).parent.parent / "streamlit_app.py"
SALARY = b"Salary letter. Sara Khan will earn 900 dollars per month from March."
SAMPLE_QUESTION = "How long do refunds take?"


class FakeEmbedder:
    """Every text gets the same vector, so every stored chunk matches every question."""

    def __init__(self, model, revision):
        pass

    def embed_documents(self, texts):
        return np.array([[1.0, 0.0]] * len(texts), dtype=np.float32)

    def embed_query(self, question):
        return np.array([1.0, 0.0], dtype=np.float32)


class FakeLLM:
    def __init__(self):
        self.reply = "They take 5 working days [S1]."

    def invoke(self, messages):
        if isinstance(self.reply, Exception):
            raise self.reply
        return AIMessage(content=self.reply)


@pytest.fixture
def llm(monkeypatch, tmp_path):
    """Set up a clean site with fakes, and return the fake model so a test can change it."""
    fake_llm = FakeLLM()
    monkeypatch.setattr("app.embeddings.Embedder", FakeEmbedder)
    monkeypatch.setattr("app.llm.make_llm", lambda *settings: fake_llm)
    monkeypatch.setattr(config, "VISITS_DIR", tmp_path / "visits")
    st.cache_resource.clear()
    yield fake_llm
    st.cache_resource.clear()


def open_page() -> AppTest:
    return AppTest.from_file(PAGE, default_timeout=30).run()


def click(page: AppTest, label: str) -> None:
    next(button for button in page.button if button.label == label).click().run()


def all_text(page: AppTest) -> str:
    return "\n".join(element.value for element in [*page.markdown, *page.text, *page.subheader])


def delete_buttons(page: AppTest) -> list:
    """One per document in the list."""
    return [button for button in page.button if button.key and button.key.startswith("delete_")]


def test_the_sample_document_can_be_asked_about(llm):
    page = open_page()

    click(page, "Try a sample document")
    click(page, SAMPLE_QUESTION)

    assert not page.exception
    assert SAMPLE_QUESTION in [heading.value for heading in page.subheader]
    assert "They take 5 working days" in all_text(page)
    assert "Unopened items can be returned" in all_text(page)  # the passage behind the answer


def test_an_uploaded_file_is_added_only_once(llm):
    page = open_page()

    page.file_uploader[0].upload("sara.txt", SALARY, "text/plain").run()
    page.run()  # any later click runs the page again

    assert len(delete_buttons(page)) == 1
    assert not page.error


def test_a_file_that_cannot_be_read_shows_a_message(llm):
    page = open_page()

    page.file_uploader[0].upload("empty.txt", b"", "text/plain").run()

    assert len(page.error) == 1
    assert not page.exception


def test_deleting_a_document_also_removes_answers_that_show_its_text(llm):
    page = open_page()
    click(page, "Try a sample document")
    click(page, SAMPLE_QUESTION)

    delete_buttons(page)[0].click().run()

    assert "Unopened items can be returned" not in all_text(page)
    assert "They take 5 working days" not in all_text(page)


def test_an_unexpected_error_never_shows_its_details(llm):
    page = open_page()
    click(page, "Try a sample document")
    llm.reply = RuntimeError("secret detail")

    click(page, SAMPLE_QUESTION)

    assert len(page.error) == 1
    assert "secret detail" not in page.error[0].value
    assert not page.exception


def test_a_missing_api_key_shows_a_friendly_message(monkeypatch, tmp_path):
    monkeypatch.setattr("app.embeddings.Embedder", FakeEmbedder)
    monkeypatch.setattr(config, "VISITS_DIR", tmp_path / "visits")
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    st.cache_resource.clear()

    page = open_page()

    assert "not set up yet" in page.error[0].value
    assert not page.exception
    assert not page.file_uploader
