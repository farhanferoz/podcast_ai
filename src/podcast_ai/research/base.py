"""Abstract base for research engines."""

from abc import ABC, abstractmethod

from podcast_ai.models.research import ResearchDoc, SourceMaterial
from podcast_ai.models.topic import TopicSpec


class ResearchEngine(ABC):
    """Ingests source materials and builds a structured, cited knowledge base."""

    @abstractmethod
    async def research(
        self,
        topic: TopicSpec,
        sources: list[SourceMaterial],
    ) -> ResearchDoc:
        """Run research pipeline: ingest sources, extract facts, build knowledge base.

        Returns a ResearchDoc with timeline, key events, figures, and per-episode research notes.
        Every fact must have a SourceCitation.
        """
