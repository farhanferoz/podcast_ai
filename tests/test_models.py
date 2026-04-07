"""Tests for core data models."""

from podcast_ai.models import (
    EpisodeOutline,
    EpisodeScript,
    ScriptSection,
    SectionOutline,
    SeriesOutline,
    SourceCitation,
    StyleProfile,
    TopicSpec,
)


class TestTopicSpec:
    def test_basic_creation(self):
        topic = TopicSpec(
            title="History of the City of London",
            scope="From Roman Londinium to the modern City",
            num_episodes=10,
        )
        assert topic.words_per_episode == 6750
        assert topic.total_words == 67500

    def test_custom_wpm(self):
        topic = TopicSpec(
            title="Test",
            scope="Test scope",
            num_episodes=1,
            episode_duration_minutes=30,
            words_per_minute=120,
        )
        assert topic.words_per_episode == 3600


class TestStyleProfile:
    def test_basic_creation(self):
        style = StyleProfile(
            name="test_style",
            display_name="Test Style",
            description="A test style",
            techniques=["rhetorical_questions", "scene_setting"],
        )
        assert style.name == "test_style"
        assert "PAUSE" in style.production_markers
        assert style.episode_structure.sections_per_episode == (8, 12)


class TestScriptModels:
    def test_section_word_count(self):
        section = ScriptSection(
            section_number=1,
            title="Introduction",
            text="one two three four five six seven eight nine ten",
        )
        assert section.word_count == 10

    def test_episode_script_properties(self):
        script = EpisodeScript(
            episode_number=1,
            title="Test Episode",
            sections=[
                ScriptSection(section_number=1, title="S1", text="One two three."),
                ScriptSection(section_number=2, title="S2", text="Four five six seven."),
            ],
        )
        assert script.total_words == 7
        assert "One two three." in script.full_text
        assert "Four five six seven." in script.full_text

    def test_series_outline(self):
        outline = SeriesOutline(
            series_title="Test Series",
            episodes=[
                EpisodeOutline(
                    episode_number=1,
                    title="Episode 1",
                    narrative_arc="The beginning",
                    sections=[
                        SectionOutline(
                            section_number=1,
                            title="Intro",
                            description="Set the scene",
                        ),
                    ],
                ),
            ],
        )
        assert len(outline.episodes) == 1
        assert len(outline.episodes[0].sections) == 1


class TestSourceCitation:
    def test_citation(self):
        citation = SourceCitation(
            source_title="A History of London",
            location="Chapter 3, p. 42",
            quote="London was founded as Londinium by the Romans.",
        )
        assert citation.source_title == "A History of London"
