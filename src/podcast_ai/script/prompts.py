"""Prompt templates for hierarchical script generation.

All prompts are parameterized by StyleProfile — no style-specific content is hardcoded.
"""

from podcast_ai.models.research import EpisodeResearch, ResearchDoc
from podcast_ai.models.script import EpisodeOutline, ScriptSection, SeriesOutline
from podcast_ai.models.style import StyleProfile
from podcast_ai.models.topic import TopicSpec


def _format_techniques(style: StyleProfile) -> str:
    """Format style techniques into prompt-ready text."""
    lines = []
    for technique in style.techniques:
        desc = style.technique_descriptions.get(technique, "")
        if desc:
            lines.append(f"- **{technique}**: {desc.strip()}")
        else:
            lines.append(f"- **{technique}**")
    return "\n".join(lines)


def _format_examples(style: StyleProfile) -> str:
    """Format example excerpts for few-shot prompting."""
    if not style.example_excerpts:
        return "No examples provided."
    parts = []
    for i, excerpt in enumerate(style.example_excerpts, 1):
        parts.append(f"### Example {i}\n{excerpt.strip()}")
    return "\n\n".join(parts)


def _format_markers(style: StyleProfile) -> str:
    """Format production marker guidelines."""
    markers = ", ".join(f"[{m}]" for m in style.production_markers)
    return (
        f"Use these production markers where appropriate: {markers}\n"
        "Format: [MARKER: detail] — e.g., [MUSIC: dramatic drums], [PAUSE: 2s], "
        "[EMPHASIS: key phrase], [SFX: cannon fire].\n"
        "Place markers on their own line, before the text they apply to."
    )


def _format_research_summary(research: ResearchDoc) -> str:
    """Format research doc into a concise summary for outline generation."""
    parts = [f"# Research Summary: {research.topic_title}\n"]
    parts.append(f"**Scope:** {research.scope}\n")

    if research.timeline:
        parts.append("## Key Timeline Events")
        for event in research.timeline:
            citations = ", ".join(f"[{c.source_title}]" for c in event.citations)
            parts.append(f"- **{event.date_or_period}** — {event.title}: {event.description}"
                         f" {citations}")
        parts.append("")

    if research.key_figures:
        parts.append("## Key Figures")
        for figure in research.key_figures:
            parts.append(f"- **{figure.name}** ({figure.role}): {figure.description}")
        parts.append("")

    return "\n".join(parts)


def _format_episode_research(ep: EpisodeResearch) -> str:
    """Format episode-specific research notes."""
    parts = [f"# Episode {ep.episode_number}: {ep.title}\n"]
    parts.append(f"**Scope:** {ep.scope}\n")

    if ep.narrative_arc:
        parts.append(f"**Narrative arc:** {ep.narrative_arc}\n")

    if ep.key_events:
        parts.append("## Key Events")
        for event in ep.key_events:
            citations = ", ".join(
                f"[SOURCE: {c.source_title}, {c.location}]" for c in event.citations
            )
            parts.append(f"- **{event.date_or_period}** — {event.title}: "
                         f"{event.description} {citations}")
        parts.append("")

    if ep.key_figures:
        parts.append("## Key Figures")
        for figure in ep.key_figures:
            parts.append(f"- **{figure.name}** ({figure.role}): {figure.description}")
        parts.append("")

    if ep.primary_source_quotes:
        parts.append("## Primary Source Quotes")
        for citation in ep.primary_source_quotes:
            if citation.quote:
                parts.append(f'- "{citation.quote}" — {citation.source_title}, '
                             f"{citation.location}")
        parts.append("")

    if ep.notes:
        parts.append(f"## Additional Notes\n{ep.notes}\n")

    return "\n".join(parts)


def build_series_outline_prompt(
    topic: TopicSpec,
    research: ResearchDoc,
    style: StyleProfile,
) -> str:
    """Build the prompt for generating a series outline."""
    return f"""You are a podcast scriptwriter creating a series outline.

## Task
Create a {topic.num_episodes}-episode series outline for "{topic.title}".
Each episode is ~{topic.episode_duration_minutes} minutes (~{topic.words_per_episode} words).

## Style: {style.display_name}
{style.description}

## Research
{_format_research_summary(research)}

## Instructions
For each episode, provide:
1. **Episode number and title**
2. **Scope** — what time period / events / themes this episode covers
3. **Narrative arc** — the story arc of this episode (setup → tension → climax → resolution)
4. **Key events and figures** featured
5. **Hook** — how this episode connects to the next

Ensure the episodes flow naturally as a series with an overarching narrative arc.
The series should build in intensity and complexity.

## Output Format
Return a JSON object matching this structure:
```json
{{
  "series_title": "...",
  "episodes": [
    {{
      "episode_number": 1,
      "title": "...",
      "narrative_arc": "...",
      "sections": []
    }}
  ]
}}
```
Leave `sections` empty — those will be generated in the next step.
Return ONLY the JSON, no other text."""


def build_episode_outline_prompt(
    series_outline: SeriesOutline,
    episode_research: EpisodeResearch,
    style: StyleProfile,
) -> str:
    """Build the prompt for generating a detailed episode outline."""
    # Find this episode in the series outline
    episode_summary = ""
    for ep in series_outline.episodes:
        if ep.episode_number == episode_research.episode_number:
            episode_summary = (
                f"**Title:** {ep.title}\n**Narrative arc:** {ep.narrative_arc}"
            )
            break

    min_sections, max_sections = style.episode_structure.sections_per_episode
    min_words, max_words = style.episode_structure.words_per_section

    return f"""You are a podcast scriptwriter creating a detailed episode outline.

## Series: {series_outline.series_title}
{episode_summary}

## Episode Research
{_format_episode_research(episode_research)}

## Style: {style.display_name}
Episode structure sections: {", ".join(style.episode_structure.sections)}

## Instructions
Break this episode into {min_sections}-{max_sections} sections.
Each section should be {min_words}-{max_words} words when fully written.

For each section, provide:
1. **Section number** (sequential)
2. **Title** — descriptive title
3. **Description** — 1-2 sentences: what happens, what argument is made, what the listener learns
4. **Target words** — how long this section should be

The sections should follow the episode's narrative arc and build toward the climax.

## Output Format
Return a JSON object:
```json
{{
  "episode_number": {episode_research.episode_number},
  "title": "...",
  "narrative_arc": "...",
  "sections": [
    {{
      "section_number": 1,
      "title": "...",
      "description": "...",
      "target_words": 650
    }}
  ]
}}
```
Return ONLY the JSON, no other text."""


def build_section_prompt(
    series_outline: SeriesOutline,
    episode_outline: EpisodeOutline,
    episode_research: EpisodeResearch,
    section_outline: "EpisodeOutline.sections",
    style: StyleProfile,
    previous_section: ScriptSection | None = None,
) -> str:
    """Build the prompt for generating a single script section.

    This is where the magic happens — each section is generated with full context:
    series outline, episode outline, previous section tail, research notes, and style guide.
    """
    # Series context (brief)
    episode_titles = "\n".join(
        f"  {ep.episode_number}. {ep.title}" for ep in series_outline.episodes
    )
    series_context = f"Series: {series_outline.series_title}\nEpisodes:\n{episode_titles}"

    # Episode context
    section_titles = "\n".join(
        f"  {s.section_number}. {s.title} — {s.description}"
        for s in episode_outline.sections
    )
    episode_context = (
        f"Episode {episode_outline.episode_number}: {episode_outline.title}\n"
        f"Arc: {episode_outline.narrative_arc}\n"
        f"Sections:\n{section_titles}"
    )

    # Continuity from previous section
    continuity = ""
    if previous_section:
        # Last ~200 words for flow continuity
        words = previous_section.text.split()
        tail = " ".join(words[-200:]) if len(words) > 200 else previous_section.text
        continuity = f"""## Previous Section (for continuity)
The previous section ended with:
---
{tail}
---
Ensure smooth flow from this into your section. Do NOT repeat content."""

    return f"""You are a podcast scriptwriter writing a single section of a podcast episode.

## Context
{series_context}

{episode_context}

## Current Section
**Section {section_outline.section_number}: {section_outline.title}**
{section_outline.description}
Target length: ~{section_outline.target_words} words

{continuity}

## Research Notes
{_format_episode_research(episode_research)}

## Style Guide: {style.display_name}
{style.description}

### Narrative Techniques to Use
{_format_techniques(style)}

### Example Excerpts (match this style)
{_format_examples(style)}

### Production Markers
{_format_markers(style)}

## Critical Rules
1. **Every factual claim MUST have a source citation** in the format [SOURCE: title, location].
2. Write ~{section_outline.target_words} words (±10%).
3. Match the style guide — use the narrative techniques listed above.
4. Include production markers where they enhance the narrative.
5. This is narration, not an essay. Write for the ear, not the eye.
6. Do NOT include section titles or headings in the output — just the narration text.
7. Do NOT start with "Welcome to" or "In this episode" unless this is the introduction section.

## Output
Write ONLY the narration text for this section. Include [SOURCE: ...] citations inline
and [MARKER: detail] production annotations on their own lines where appropriate."""
