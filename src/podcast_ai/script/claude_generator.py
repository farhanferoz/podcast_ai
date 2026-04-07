"""Claude API-based script generator — concrete implementation of ScriptGenerator."""

import json
import logging
import re

import anthropic

from podcast_ai.models.research import EpisodeResearch, ResearchDoc, SourceCitation
from podcast_ai.models.script import (
    EpisodeOutline,
    EpisodeScript,
    MarkerType,
    ProductionMarker,
    ScriptSection,
    SeriesOutline,
)
from podcast_ai.models.style import StyleProfile
from podcast_ai.models.topic import TopicSpec
from podcast_ai.script.base import ScriptGenerator
from podcast_ai.script.prompts import (
    build_episode_outline_prompt,
    build_section_prompt,
    build_series_outline_prompt,
)

logger = logging.getLogger(__name__)


def _extract_json(text: str) -> dict:
    """Extract JSON from a response that may contain markdown code fences."""
    # Try to find JSON in code fences first
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if match:
        text = match.group(1)
    return json.loads(text.strip())


def _parse_citations(text: str) -> list[SourceCitation]:
    """Extract [SOURCE: title, location] citations from text."""
    citations = []
    for match in re.finditer(r"\[SOURCE:\s*([^,\]]+),?\s*([^\]]*)\]", text):
        citations.append(SourceCitation(
            source_title=match.group(1).strip(),
            location=match.group(2).strip() if match.group(2) else "",
        ))
    return citations


def _parse_markers(text: str) -> list[ProductionMarker]:
    """Extract [MARKER: detail] production annotations from text."""
    markers = []
    valid_types = {m.value for m in MarkerType}
    for match in re.finditer(r"\[([A-Z]+)(?::\s*([^\]]*))?\]", text):
        marker_type_str = match.group(1)
        if marker_type_str in valid_types:
            markers.append(ProductionMarker(
                marker_type=MarkerType(marker_type_str),
                detail=match.group(2).strip() if match.group(2) else "",
                position=match.start(),
            ))
    return markers


class ClaudeScriptGenerator(ScriptGenerator):
    """Script generator using the Claude API for all generation steps."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        max_retries: int = 2,
    ):
        self.client = anthropic.Anthropic()
        self.model = model
        self.max_retries = max_retries

    def _call_claude(self, prompt: str, max_tokens: int = 4096) -> str:
        """Make a Claude API call with retry logic."""
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                )
                return response.content[0].text
            except anthropic.APIError as e:
                if attempt == self.max_retries:
                    raise
                logger.warning("Claude API error (attempt %d/%d): %s",
                               attempt + 1, self.max_retries + 1, e)
        raise RuntimeError("Unreachable")  # pragma: no cover

    async def generate_series_outline(
        self,
        topic: TopicSpec,
        research: ResearchDoc,
        style: StyleProfile,
    ) -> SeriesOutline:
        prompt = build_series_outline_prompt(topic, research, style)
        response = self._call_claude(prompt)
        data = _extract_json(response)
        return SeriesOutline(**data)

    async def generate_episode_outline(
        self,
        series_outline: SeriesOutline,
        episode_research: EpisodeResearch,
        style: StyleProfile,
    ) -> EpisodeOutline:
        prompt = build_episode_outline_prompt(series_outline, episode_research, style)
        response = self._call_claude(prompt)
        data = _extract_json(response)
        return EpisodeOutline(**data)

    async def generate_episode_script(
        self,
        series_outline: SeriesOutline,
        episode_outline: EpisodeOutline,
        episode_research: EpisodeResearch,
        style: StyleProfile,
    ) -> EpisodeScript:
        """Generate the full episode script, section by section.

        Each section is generated with context from the series outline, episode outline,
        previous section tail, and episode research notes — per the hierarchical approach.
        """
        sections: list[ScriptSection] = []
        previous_section: ScriptSection | None = None

        for section_outline in episode_outline.sections:
            logger.info(
                "Generating section %d/%d: %s",
                section_outline.section_number,
                len(episode_outline.sections),
                section_outline.title,
            )

            prompt = build_section_prompt(
                series_outline=series_outline,
                episode_outline=episode_outline,
                episode_research=episode_research,
                section_outline=section_outline,
                style=style,
                previous_section=previous_section,
            )

            # Sections need more tokens — ~800 words ≈ ~1200 tokens + markers + citations
            text = self._call_claude(prompt, max_tokens=4096)

            citations = _parse_citations(text)
            markers = _parse_markers(text)

            section = ScriptSection(
                section_number=section_outline.section_number,
                title=section_outline.title,
                text=text,
                citations=citations,
                markers=markers,
            )
            sections.append(section)
            previous_section = section

        return EpisodeScript(
            episode_number=episode_outline.episode_number,
            title=episode_outline.title,
            sections=sections,
        )
