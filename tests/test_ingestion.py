import fitz

from src.ingestion.chunk_documents import split_text
from src.ingestion.extract_pdfs import extract_pdf


def test_split_text_preserves_overlap():
    chunks = split_text("abcdefghij", chunk_size=6, overlap=2)

    assert chunks == ["abcdef", "efghij"]


def test_split_text_rejects_invalid_overlap():
    try:
        split_text("text", chunk_size=4, overlap=4)
    except ValueError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_extract_pdf_writes_page_metadata(tmp_path):
    company_dir = tmp_path / "raw" / "infosys"
    company_dir.mkdir(parents=True)
    pdf_path = company_dir / "report.pdf"

    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Annual report test page")
    document.save(pdf_path)
    document.close()

    processed_dir = tmp_path / "processed"
    record = extract_pdf(pdf_path, processed_dir)

    assert record["company"] == "infosys"
    assert record["page_count"] == 1
    assert record["pages"][0]["page_number"] == 1
