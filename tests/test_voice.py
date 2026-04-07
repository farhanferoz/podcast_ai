"""Tests for voice synthesis — chunking and marker processing."""

from podcast_ai.voice.chunker import _extract_markers, chunk_script_text


class TestExtractMarkers:
    def test_pause_marker(self):
        text = "Before. [PAUSE: 2s] After."
        cleaned, pauses = _extract_markers(text)
        assert "[PAUSE" not in cleaned
        assert "Before." in cleaned
        assert "After." in cleaned
        assert len(pauses) == 1
        assert pauses[0]["duration"] == 2.0

    def test_pause_marker_no_duration(self):
        text = "Before. [PAUSE] After."
        cleaned, pauses = _extract_markers(text)
        assert len(pauses) == 1
        assert pauses[0]["duration"] == 1.5  # default

    def test_music_marker(self):
        text = "[MUSIC: dramatic drums]\nThe battle began."
        cleaned, pauses = _extract_markers(text)
        assert "[MUSIC" not in cleaned
        assert "The battle began." in cleaned
        assert len(pauses) == 1
        assert pauses[0]["duration"] == 2.0

    def test_sfx_marker_stripped(self):
        text = "[SFX: cannon fire] Boom!"
        cleaned, pauses = _extract_markers(text)
        assert "[SFX" not in cleaned
        assert "Boom!" in cleaned

    def test_emphasis_marker_stripped(self):
        text = "[EMPHASIS: key point] This is important."
        cleaned, pauses = _extract_markers(text)
        assert "[EMPHASIS" not in cleaned
        assert "This is important." in cleaned

    def test_multiple_markers(self):
        text = (
            "[MUSIC: intro]\nWelcome. [PAUSE: 1s] "
            "Let me tell you a story. [EMPHASIS: dramatic]\n"
            "[SFX: wind] The wind howled."
        )
        cleaned, pauses = _extract_markers(text)
        assert "[MUSIC" not in cleaned
        assert "[PAUSE" not in cleaned
        assert "[EMPHASIS" not in cleaned
        assert "[SFX" not in cleaned
        assert "Welcome." in cleaned
        assert "The wind howled." in cleaned


class TestChunkScriptText:
    def test_short_text_single_chunk(self):
        text = "This is a short piece of text."
        chunks = chunk_script_text(text)
        assert len(chunks) == 1
        assert chunks[0].text == text

    def test_paragraphs_split(self):
        text = "First paragraph here.\n\nSecond paragraph here."
        chunks = chunk_script_text(text)
        assert len(chunks) == 2
        assert chunks[0].text == "First paragraph here."
        assert chunks[1].text == "Second paragraph here."

    def test_long_paragraph_split_at_sentences(self):
        # Create a paragraph longer than max_chars
        sentences = [f"This is sentence number {i}." for i in range(50)]
        text = " ".join(sentences)
        chunks = chunk_script_text(text, max_chars=200)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.text) <= 200

    def test_markers_removed_from_output(self):
        text = "[MUSIC: dramatic]\nThe story begins. [PAUSE: 2s] And continues here."
        chunks = chunk_script_text(text)
        for chunk in chunks:
            assert "[MUSIC" not in chunk.text
            assert "[PAUSE" not in chunk.text

    def test_pauses_applied_to_chunks(self):
        text = "Part one.\n\n[PAUSE: 3s]\n\nPart two."
        chunks = chunk_script_text(text)
        assert len(chunks) == 2
        # Pauses should be distributed
        total_pause = sum(c.pause_before_seconds + c.pause_after_seconds for c in chunks)
        assert total_pause > 0

    def test_empty_text(self):
        chunks = chunk_script_text("")
        assert chunks == []
