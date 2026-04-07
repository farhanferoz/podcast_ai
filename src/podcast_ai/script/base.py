"""Abstract base for script generators."""

from abc import ABC, abstractmethod

from podcast_ai.models.research import EpisodeResearch, ResearchDoc
from podcast_ai.models.script import EpisodeOutline, EpisodeScript, SeriesOutline
from podcast_ai.models.style import StyleProfile
from podcast_ai.models.topic import TopicSpec


class ScriptGenerator(ABC):
    """Hierarchical script generation: series outline → episode outlines → sections → assembly."""

    @abstractmethod
    async def generate_series_outline(
        self,
        topic: TopicSpec,
        research: ResearchDoc,
        style: StyleProfile,
    ) -> SeriesOutline:
        """Generate the top-level series outline with episode breakdowns."""

    @abstractmethod
    async def generate_episode_outline(
        self,
        series_outline: SeriesOutline,
        episode_research: EpisodeResearch,
        style: StyleProfile,
    ) -> EpisodeOutline:
        """Generate a detailed section-by-section outline for one episode."""

    @abstractmethod
    async def generate_episode_script(
        self,
        series_outline: SeriesOutline,
        episode_outline: EpisodeOutline,
        episode_research: EpisodeResearch,
        style: StyleProfile,
    ) -> EpisodeScript:
        """Generate the full script for one episode, section by section."""
