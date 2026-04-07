"""Tests for script generation — prompts, parsers, and helpers."""

from podcast_ai.models.research import (
    EpisodeResearch,
    KeyEvent,
    KeyFigure,
    ResearchDoc,
    SourceCitation,
)
from podcast_ai.models.script import (
    EpisodeOutline,
    SectionOutline,
    SeriesOutline,
)
from podcast_ai.models.style import StyleProfile
from podcast_ai.models.topic import TopicSpec
from podcast_ai.script.claude_generator import _extract_json, _parse_citations, _parse_markers
from podcast_ai.script.prompts import (
    build_episode_outline_prompt,
    build_section_prompt,
    build_series_outline_prompt,
)

# --- Fixtures ---

STYLE = StyleProfile(
    name="test_style",
    display_name="Test Narrator",
    description="A dramatic narrator with vivid scene-setting.",
    techniques=["rhetorical_questions", "scene_setting"],
    technique_descriptions={
        "rhetorical_questions": "Engage the listener with direct questions.",
        "scene_setting": "Paint vivid pictures with sensory details.",
    },
    example_excerpts=["Imagine standing at the gates of Rome..."],
)

TOPIC = TopicSpec(
    title="History of Rome",
    scope="From founding to fall of the Republic",
    num_episodes=3,
    episode_duration_minutes=45,
)

RESEARCH = ResearchDoc(
    topic_title="History of Rome",
    scope="From founding to fall of the Republic",
    sources=[],
    timeline=[
        KeyEvent(
            title="Founding of Rome",
            date_or_period="753 BC",
            description="Romulus founds the city.",
            citations=[SourceCitation(source_title="Livy", location="Book I")],
        ),
    ],
    key_figures=[
        KeyFigure(name="Romulus", role="Founder", description="Legendary founder of Rome."),
    ],
)

EPISODE_RESEARCH = EpisodeResearch(
    episode_number=1,
    title="The Founding",
    scope="The legendary founding of Rome",
    key_events=RESEARCH.timeline,
    key_figures=RESEARCH.key_figures,
    primary_source_quotes=[
        SourceCitation(
            source_title="Livy",
            location="Book I, Ch 4",
            quote="Such is the story of the founding of Rome.",
        ),
    ],
    narrative_arc="From myth to the establishment of a city",
)

SERIES_OUTLINE = SeriesOutline(
    series_title="History of Rome",
    episodes=[
        EpisodeOutline(
            episode_number=1,
            title="The Founding",
            narrative_arc="From myth to city",
            sections=[
                SectionOutline(
                    section_number=1,
                    title="The Legend",
                    description="Romulus and Remus myth.",
                    target_words=600,
                ),
                SectionOutline(
                    section_number=2,
                    title="The City Rises",
                    description="The founding acts.",
                    target_words=650,
                ),
            ],
        ),
    ],
)


# --- Tests ---


class TestExtractJson:
    def test_plain_json(self):
        result = _extract_json('{"key": "value"}')
        assert result == {"key": "value"}

    def test_json_in_code_fence(self):
        text = '```json\n{"key": "value"}\n```'
        result = _extract_json(text)
        assert result == {"key": "value"}

    def test_json_in_plain_code_fence(self):
        text = 'Some text\n```\n{"key": "value"}\n```\nMore text'
        result = _extract_json(text)
        assert result == {"key": "value"}


class TestParseCitations:
    def test_basic_citation(self):
        text = "Rome was founded in 753 BC [SOURCE: Livy, Book I, Ch 4]."
        citations = _parse_citations(text)
        assert len(citations) == 1
        assert citations[0].source_title == "Livy"
        assert citations[0].location == "Book I, Ch 4"

    def test_multiple_citations(self):
        text = (
            "Fact one [SOURCE: Book A, p.1]. "
            "Fact two [SOURCE: Book B, p.2]."
        )
        citations = _parse_citations(text)
        assert len(citations) == 2

    def test_no_citations(self):
        assert _parse_citations("No sources here.") == []


class TestParseMarkers:
    def test_basic_markers(self):
        text = "[MUSIC: dramatic drums]\nThe battle began.\n[PAUSE: 2s]"
        markers = _parse_markers(text)
        assert len(markers) == 2
        assert markers[0].marker_type.value == "MUSIC"
        assert markers[0].detail == "dramatic drums"
        assert markers[1].marker_type.value == "PAUSE"

    def test_ignores_source_brackets(self):
        text = "[SOURCE: Livy, Book I] and [EMPHASIS: key point]"
        markers = _parse_markers(text)
        # SOURCE is not a valid MarkerType, should be skipped
        assert len(markers) == 1
        assert markers[0].marker_type.value == "EMPHASIS"


class TestPromptBuilders:
    def test_series_outline_prompt_contains_key_elements(self):
        prompt = build_series_outline_prompt(TOPIC, RESEARCH, STYLE)
        assert "History of Rome" in prompt
        assert "3-episode" in prompt
        assert "Test Narrator" in prompt
        assert "753 BC" in prompt
        assert "Romulus" in prompt
        assert "JSON" in prompt

    def test_episode_outline_prompt_contains_key_elements(self):
        prompt = build_episode_outline_prompt(SERIES_OUTLINE, EPISODE_RESEARCH, STYLE)
        assert "The Founding" in prompt
        assert "753 BC" in prompt
        assert "Livy" in prompt
        assert "8-12 sections" in prompt  # from default style

    def test_section_prompt_contains_context(self):
        section_outline = SERIES_OUTLINE.episodes[0].sections[0]
        prompt = build_section_prompt(
            series_outline=SERIES_OUTLINE,
            episode_outline=SERIES_OUTLINE.episodes[0],
            episode_research=EPISODE_RESEARCH,
            section_outline=section_outline,
            style=STYLE,
            previous_section=None,
        )
        assert "The Legend" in prompt
        assert "rhetorical_questions" in prompt
        assert "scene_setting" in prompt
        assert "Imagine standing at the gates of Rome" in prompt
        assert "[SOURCE:" in prompt
        assert "Previous Section" not in prompt  # no previous section

    def test_section_prompt_includes_previous_section(self):
        from podcast_ai.models.script import ScriptSection

        prev = ScriptSection(
            section_number=1,
            title="Previous",
            text="And so the legend began, echoing through the centuries.",
        )
        section_outline = SERIES_OUTLINE.episodes[0].sections[1]
        prompt = build_section_prompt(
            series_outline=SERIES_OUTLINE,
            episode_outline=SERIES_OUTLINE.episodes[0],
            episode_research=EPISODE_RESEARCH,
            section_outline=section_outline,
            style=STYLE,
            previous_section=prev,
        )
        assert "Previous Section" in prompt
        assert "echoing through the centuries" in prompt
