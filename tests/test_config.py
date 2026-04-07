"""Tests for configuration loading."""

from pathlib import Path

import pytest

from podcast_ai.config.loader import load_style_profile

STYLES_DIR = Path(__file__).parent.parent / "styles"


class TestStyleProfileLoader:
    def test_load_dan_carlin(self):
        profile = load_style_profile("dan_carlin", styles_dir=STYLES_DIR)
        assert profile.name == "dan_carlin"
        assert profile.display_name == "Dan Carlin"
        assert len(profile.techniques) == 10
        assert "theater_of_the_mind" in profile.techniques
        assert "rhetorical_questions" in profile.technique_descriptions
        assert len(profile.example_excerpts) == 2
        assert profile.words_per_minute == 150
        assert profile.episode_structure.sections_per_episode == (8, 12)

    def test_load_nonexistent_profile(self):
        with pytest.raises(FileNotFoundError, match="not_a_real_style"):
            load_style_profile("not_a_real_style", styles_dir=STYLES_DIR)

    def test_available_profiles_in_error(self):
        with pytest.raises(FileNotFoundError, match="dan_carlin"):
            load_style_profile("nonexistent", styles_dir=STYLES_DIR)
