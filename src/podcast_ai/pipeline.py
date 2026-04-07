"""Pipeline orchestrator — ties all stages together with human review gates.

Each stage writes its output to disk (JSON) so the pipeline can be resumed from any point.
"""

import json
import logging
from pathlib import Path

from podcast_ai.models.research import EpisodeResearch, ResearchDoc, SourceMaterial, SourceType
from podcast_ai.models.script import EpisodeOutline, EpisodeScript, SeriesOutline
from podcast_ai.models.style import StyleProfile
from podcast_ai.models.topic import TopicSpec
from podcast_ai.research.claude_researcher import ClaudeResearchEngine
from podcast_ai.script.claude_generator import ClaudeScriptGenerator

logger = logging.getLogger(__name__)


class Pipeline:
    """Orchestrates the full podcast generation pipeline.

    Stages:
    1. Research — ingest sources, build knowledge base
    2. Series outline — generate episode breakdown
    3. Episode outlines — detailed section plans
    4. Scripts — section-by-section generation
    5. Voice synthesis — TTS with voice cloning
    6. Audio production — post-production polish

    Each stage saves output to `output_dir/` for resumability.
    Human review gates pause between stages 2→3 and 4→5.
    """

    def __init__(
        self,
        topic: TopicSpec,
        style: StyleProfile,
        output_dir: Path,
        sources_dir: Path | None = None,
        model: str = "claude-sonnet-4-20250514",
    ):
        self.topic = topic
        self.style = style
        self.output_dir = output_dir
        self.sources_dir = sources_dir
        self.model = model

        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.research_dir = output_dir / "research"
        self.outlines_dir = output_dir / "outlines"
        self.scripts_dir = output_dir / "scripts"
        self.audio_dir = output_dir / "audio"

        for d in [self.research_dir, self.outlines_dir, self.scripts_dir, self.audio_dir]:
            d.mkdir(exist_ok=True)

    def _load_sources(self) -> list[SourceMaterial]:
        """Discover source materials from the sources directory."""
        if not self.sources_dir or not self.sources_dir.exists():
            return []

        sources = []
        for path in sorted(self.sources_dir.iterdir()):
            if path.suffix == ".txt":
                source_type = SourceType.TEXT
            elif path.suffix == ".pdf":
                source_type = SourceType.PDF
            else:
                continue
            sources.append(SourceMaterial(
                title=path.stem.replace("_", " ").replace("-", " ").title(),
                source_type=source_type,
                path_or_url=str(path),
            ))
            logger.info("Found source: %s (%s)", path.stem, source_type.value)

        return sources

    def _save_json(self, data: dict | list, path: Path) -> None:
        """Save data as formatted JSON."""
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        logger.info("Saved: %s", path)

    def _load_json(self, path: Path) -> dict | list:
        """Load JSON from file."""
        with open(path) as f:
            return json.load(f)

    async def run_research(self) -> ResearchDoc:
        """Stage 1: Research — ingest sources and build knowledge base."""
        output_path = self.research_dir / "research_doc.json"

        # Check for cached result
        if output_path.exists():
            logger.info("Loading cached research from %s", output_path)
            data = self._load_json(output_path)
            return ResearchDoc(**data)

        sources = self._load_sources()
        if not sources:
            logger.warning("No source materials found. Proceeding with empty research.")
            return ResearchDoc(
                topic_title=self.topic.title,
                scope=self.topic.scope,
                sources=[],
            )

        engine = ClaudeResearchEngine(model=self.model)
        research = await engine.research(self.topic, sources)

        self._save_json(research.model_dump(), output_path)
        return research

    async def run_series_outline(self, research: ResearchDoc) -> SeriesOutline:
        """Stage 2: Generate series outline."""
        output_path = self.outlines_dir / "series_outline.json"

        if output_path.exists():
            logger.info("Loading cached series outline from %s", output_path)
            data = self._load_json(output_path)
            return SeriesOutline(**data)

        generator = ClaudeScriptGenerator(model=self.model)
        outline = await generator.generate_series_outline(self.topic, research, self.style)

        self._save_json(outline.model_dump(), output_path)
        return outline

    async def run_episode_outlines(
        self,
        series_outline: SeriesOutline,
        research: ResearchDoc,
    ) -> list[EpisodeOutline]:
        """Stage 3: Generate detailed episode outlines."""
        outlines: list[EpisodeOutline] = []
        generator = ClaudeScriptGenerator(model=self.model)

        for ep_outline in series_outline.episodes:
            output_path = self.outlines_dir / f"episode_{ep_outline.episode_number:02d}.json"

            if output_path.exists():
                logger.info("Loading cached outline for episode %d", ep_outline.episode_number)
                data = self._load_json(output_path)
                outlines.append(EpisodeOutline(**data))
                continue

            # Find matching research
            ep_research = self._get_episode_research(research, ep_outline.episode_number)

            outline = await generator.generate_episode_outline(
                series_outline, ep_research, self.style
            )

            self._save_json(outline.model_dump(), output_path)
            outlines.append(outline)

        return outlines

    async def run_episode_scripts(
        self,
        series_outline: SeriesOutline,
        episode_outlines: list[EpisodeOutline],
        research: ResearchDoc,
    ) -> list[EpisodeScript]:
        """Stage 4: Generate full scripts for all episodes."""
        scripts: list[EpisodeScript] = []
        generator = ClaudeScriptGenerator(model=self.model)

        for ep_outline in episode_outlines:
            output_path = self.scripts_dir / f"episode_{ep_outline.episode_number:02d}.json"

            if output_path.exists():
                logger.info("Loading cached script for episode %d", ep_outline.episode_number)
                data = self._load_json(output_path)
                scripts.append(EpisodeScript(**data))
                continue

            ep_research = self._get_episode_research(research, ep_outline.episode_number)

            script = await generator.generate_episode_script(
                series_outline, ep_outline, ep_research, self.style
            )

            self._save_json(script.model_dump(), output_path)
            scripts.append(script)

            logger.info(
                "Episode %d script: %d words (~%.1f min)",
                script.episode_number, script.total_words, script.estimated_duration_minutes,
            )

        return scripts

    def _get_episode_research(self, research: ResearchDoc, episode_number: int) -> EpisodeResearch:
        """Get research notes for a specific episode, with fallback."""
        for ep in research.episodes:
            if ep.episode_number == episode_number:
                return ep
        # Fallback: create minimal research
        return EpisodeResearch(
            episode_number=episode_number,
            title=f"Episode {episode_number}",
            scope=research.scope,
            key_events=research.timeline,
            key_figures=research.key_figures,
        )

    async def run(self, stop_after: str | None = None) -> dict:
        """Run the full pipeline with optional stop point.

        Args:
            stop_after: Stop after this stage. One of:
                'research', 'series_outline', 'episode_outlines', 'scripts',
                'voice', 'audio'. None runs everything available.

        Returns:
            Dict with the outputs from each completed stage.
        """
        results: dict = {}

        # Stage 1: Research
        logger.info("=== Stage 1: Research ===")
        research = await self.run_research()
        results["research"] = research
        if stop_after == "research":
            return results

        # Stage 2: Series outline
        logger.info("=== Stage 2: Series Outline ===")
        series_outline = await self.run_series_outline(research)
        results["series_outline"] = series_outline
        if stop_after == "series_outline":
            return results

        # Stage 3: Episode outlines
        logger.info("=== Stage 3: Episode Outlines ===")
        episode_outlines = await self.run_episode_outlines(series_outline, research)
        results["episode_outlines"] = episode_outlines
        if stop_after == "episode_outlines":
            return results

        # Stage 4: Scripts
        logger.info("=== Stage 4: Episode Scripts ===")
        scripts = await self.run_episode_scripts(
            series_outline, episode_outlines, research
        )
        results["scripts"] = scripts
        if stop_after == "scripts":
            return results

        # Stages 5 & 6 (voice + audio) require GPU setup — placeholder
        logger.info("=== Script generation complete ===")
        logger.info(
            "Total: %d episodes, %d words",
            len(scripts),
            sum(s.total_words for s in scripts),
        )
        logger.info("Voice synthesis and audio production not yet integrated into pipeline.")
        logger.info("Outputs saved to: %s", self.output_dir)

        return results
