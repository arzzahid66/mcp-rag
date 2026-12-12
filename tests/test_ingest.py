import pytest

from rag_core.ingest import IngestError, load_pages, make_namespace, split


def test_load_txt_and_split_creates_stable_chunk_ids():
    text = ("Paragraph about refunds. " * 60 + "\n\n") * 3
    pages = load_pages("policy.txt", text.encode())
    chunks = split(pages, "u1-policy-abcd1234")
    assert len(chunks) > 1
    assert chunks[0].metadata["chunk_id"] == "u1-policy-abcd1234-0"
    assert [c.metadata["idx"] for c in chunks] == list(range(len(chunks)))
    assert all(len(c.page_content) <= 1000 for c in chunks)


def test_unsupported_extension_is_rejected():
    with pytest.raises(IngestError):
        load_pages("image.png", b"...")


def test_namespace_is_scoped_to_user_and_content():
    a = make_namespace(1, "My Report (final).pdf", "deadbeef" * 8)
    b = make_namespace(2, "My Report (final).pdf", "deadbeef" * 8)
    assert a == "u1-my-report-final-deadbeef"
    assert a != b
