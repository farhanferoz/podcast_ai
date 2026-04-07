"""Claude API-based research engine — builds structured knowledge base from sources."""

import json
import logging
import re

import anthropic

from podcast_ai.models.research import (
    EpisodeResearch,
    KeyEvent,
    KeyFigure,
    ResearchDoc,
    SourceCitation,
    SourceMaterial,
)
from podcast_ai.models.topic import TopicSpec
from podcast_ai.research.base import ResearchEngine
from podcast_ai.research.ingest import ingest_source

logger = logging.getLogger(__name__)

# Prompt for extracting structured research from source text
EXTRACT_PROMPT = """You are a research assistant building a knowledge base for a podcast series.

## Topic
**Title:** {title}
**Scope:** {scope}
**Number of episodes:** {num_episodes}

## Source Material: {source_title}
{source_text}

## Instructions
Extract structured information from this source material. Be thorough — include every
significant fact, event, figure, and quote that could be useful for a {num_episodes}-episode
podcast series on this topic.

**Every fact must be attributed to this source with a specific location (page, chapter, section).**

Return a JSON object with this structure:
```json
{{
  "timeline": [
    {{
      "title": "Event name",
      "date_or_period": "Date or period",
      "description": "What happened and why it matters",
      "citations": [{{"source_title": "{source_title}", "location": "page/chapter"}}]
    }}
  ],
  "key_figures": [
    {{
      "name": "Person name",
      "role": "Their role/title",
      "description": "Who they were and why they matter",
      "citations": [{{"source_title": "{source_title}", "location": "page/chapter"}}]
    }}
  ],
  "primary_source_quotes": [
    {{
      "source_title": "{source_title}",
      "location": "page/chapter",
      "quote": "Direct quote from the source"
    }}
  ],
  "notes": "Any additional context, themes, or connections worth noting"
}}
```
Return ONLY the JSON, no other text."""

# Prompt for organizing research into episode chunks
ORGANIZE_PROMPT = """You are a research assistant organizing material for a podcast series.

## Topic
**Title:** {title}
**Scope:** {scope}
**Number of episodes:** {num_episodes}
**Target duration:** {duration} minutes per episode (~{words_per_episode} words)

## Extracted Research
{research_summary}

## Instructions
Organize this research into {num_episodes} episodes. Each episode should have:
1. A clear scope and narrative arc
2. Enough material for ~{words_per_episode} words of narration
3. Natural episode boundaries (don't split events awkwardly)
4. A mix of events, figures, and primary source quotes

Return a JSON object:
```json
{{
  "episodes": [
    {{
      "episode_number": 1,
      "title": "Episode title",
      "scope": "What this episode covers",
      "narrative_arc": "The story arc of this episode",
      "key_event_titles": ["Event 1", "Event 2"],
      "key_figure_names": ["Person 1", "Person 2"],
      "notes": "Additional episode-specific notes"
    }}
  ]
}}
```
Return ONLY the JSON, no other text."""


def _extract_json(text: str) -> dict:
    """Extract JSON from a response that may contain markdown code fences."""
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if match:
        text = match.group(1)
    return json.loads(text.strip())


class ClaudeResearchEngine(ResearchEngine):
    """Research engine using Claude API to extract and structure knowledge from sources."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        max_source_chars: int = 100_000,
    ):
        self.client = anthropic.Anthropic()
        self.model = model
        self.max_source_chars = max_source_chars

    def _call_claude(self, prompt: str, max_tokens: int = 8192) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    async def research(
        self,
        topic: TopicSpec,
        sources: list[SourceMaterial],
    ) -> ResearchDoc:
        """Run the full research pipeline:
        1. Ingest all source materials
        2. Extract structured facts from each source
        3. Merge and deduplicate
        4. Organize into episode-sized chunks
        """
        all_events: list[KeyEvent] = []
        all_figures: list[KeyFigure] = []
        all_quotes: list[SourceCitation] = []
        all_notes: list[str] = []

        # Step 1 & 2: Ingest and extract from each source
        for source in sources:
            logger.info("Ingesting source: %s", source.title)
            try:
                text = ingest_source(source)
            except (FileNotFoundError, ImportError, ValueError) as e:
                logger.warning("Failed to ingest %s: %s", source.title, e)
                continue

            # Truncate very long sources to fit in context
            if len(text) > self.max_source_chars:
                logger.warning(
                    "Source %s truncated from %d to %d chars",
                    source.title, len(text), self.max_source_chars,
                )
                text = text[:self.max_source_chars]

            logger.info("Extracting research from: %s", source.title)
            prompt = EXTRACT_PROMPT.format(
                title=topic.title,
                scope=topic.scope,
                num_episodes=topic.num_episodes,
                source_title=source.title,
                source_text=text,
            )

            response = self._call_claude(prompt)
            try:
                data = _extract_json(response)
            except (json.JSONDecodeError, ValueError) as e:
                logger.warning("Failed to parse research from %s: %s", source.title, e)
                continue

            # Parse extracted data
            for event_data in data.get("timeline", []):
                citations = [SourceCitation(**c) for c in event_data.get("citations", [])]
                all_events.append(KeyEvent(
                    title=event_data["title"],
                    date_or_period=event_data["date_or_period"],
                    description=event_data["description"],
                    citations=citations,
                ))

            for figure_data in data.get("key_figures", []):
                citations = [SourceCitation(**c) for c in figure_data.get("citations", [])]
                all_figures.append(KeyFigure(
                    name=figure_data["name"],
                    role=figure_data["role"],
                    description=figure_data["description"],
                    citations=citations,
                ))

            for quote_data in data.get("primary_source_quotes", []):
                all_quotes.append(SourceCitation(**quote_data))

            if notes := data.get("notes"):
                all_notes.append(f"[{source.title}] {notes}")

        # Step 3: Build research summary for organization
        research_summary = self._build_research_summary(all_events, all_figures, all_quotes)

        # Step 4: Organize into episodes
        episodes = await self._organize_into_episodes(
            topic, research_summary, all_events, all_figures, all_quotes
        )

        return ResearchDoc(
            topic_title=topic.title,
            scope=topic.scope,
            sources=sources,
            timeline=all_events,
            key_figures=all_figures,
            episodes=episodes,
            raw_notes="\n\n".join(all_notes),
        )

    def _build_research_summary(
        self,
        events: list[KeyEvent],
        figures: list[KeyFigure],
        quotes: list[SourceCitation],
    ) -> str:
        parts = []
        if events:
            parts.append("## Timeline")
            for e in events:
                parts.append(f"- **{e.date_or_period}** — {e.title}: {e.description}")
        if figures:
            parts.append("\n## Key Figures")
            for f in figures:
                parts.append(f"- **{f.name}** ({f.role}): {f.description}")
        if quotes:
            parts.append("\n## Notable Quotes")
            for q in quotes:
                if q.quote:
                    parts.append(f'- "{q.quote}" — {q.source_title}')
        return "\n".join(parts)

    async def _organize_into_episodes(
        self,
        topic: TopicSpec,
        research_summary: str,
        all_events: list[KeyEvent],
        all_figures: list[KeyFigure],
        all_quotes: list[SourceCitation],
    ) -> list[EpisodeResearch]:
        """Use Claude to organize extracted research into episode-sized chunks."""
        prompt = ORGANIZE_PROMPT.format(
            title=topic.title,
            scope=topic.scope,
            num_episodes=topic.num_episodes,
            duration=topic.episode_duration_minutes,
            words_per_episode=topic.words_per_episode,
            research_summary=research_summary,
        )

        response = self._call_claude(prompt)
        data = _extract_json(response)

        # Build lookup dicts for matching
        events_by_title = {e.title.lower(): e for e in all_events}
        figures_by_name = {f.name.lower(): f for f in all_figures}

        episodes = []
        for ep_data in data.get("episodes", []):
            # Match events and figures to this episode
            ep_events = [
                events_by_title[t.lower()]
                for t in ep_data.get("key_event_titles", [])
                if t.lower() in events_by_title
            ]
            ep_figures = [
                figures_by_name[n.lower()]
                for n in ep_data.get("key_figure_names", [])
                if n.lower() in figures_by_name
            ]

            episodes.append(EpisodeResearch(
                episode_number=ep_data["episode_number"],
                title=ep_data["title"],
                scope=ep_data.get("scope", ""),
                key_events=ep_events,
                key_figures=ep_figures,
                primary_source_quotes=all_quotes,  # All quotes available to all episodes
                narrative_arc=ep_data.get("narrative_arc", ""),
                notes=ep_data.get("notes", ""),
            ))

        return episodes
