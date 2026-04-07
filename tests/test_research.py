"""Tests for research engine — ingestion and helpers."""

import pytest

from podcast_ai.models.research import SourceMaterial, SourceType
from podcast_ai.research.ingest import ingest_source


class TestIngestSource:
    def test_ingest_text_file(self, tmp_path):
        source_file = tmp_path / "test.txt"
        source_file.write_text("This is test content about Roman history.", encoding="utf-8")

        source = SourceMaterial(
            title="Test Source",
            source_type=SourceType.TEXT,
            path_or_url=str(source_file),
        )
        text = ingest_source(source)
        assert "Roman history" in text

    def test_ingest_missing_file(self):
        source = SourceMaterial(
            title="Missing",
            source_type=SourceType.TEXT,
            path_or_url="/nonexistent/path.txt",
        )
        with pytest.raises(FileNotFoundError):
            ingest_source(source)

    def test_ingest_pdf_missing_file(self):
        source = SourceMaterial(
            title="Missing PDF",
            source_type=SourceType.PDF,
            path_or_url="/nonexistent/path.pdf",
        )
        with pytest.raises(FileNotFoundError):
            ingest_source(source)


class TestClaudeResearcherHelpers:
    """Test the JSON extraction helper used by the researcher."""

    def test_extract_json_from_code_fence(self):
        from podcast_ai.research.claude_researcher import _extract_json

        text = '```json\n{"timeline": []}\n```'
        result = _extract_json(text)
        assert result == {"timeline": []}

    def test_extract_json_plain(self):
        from podcast_ai.research.claude_researcher import _extract_json

        result = _extract_json('{"key": "value"}')
        assert result == {"key": "value"}
