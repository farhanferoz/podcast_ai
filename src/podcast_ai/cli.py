"""CLI entry point — orchestrates the podcast generation pipeline."""

import asyncio
import logging
from pathlib import Path

import click

from podcast_ai.config.loader import load_style_profile
from podcast_ai.models.topic import TopicSpec
from podcast_ai.pipeline import Pipeline


@click.group()
@click.version_option()
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
def main(verbose: bool) -> None:
    """Podcast AI — Generate long-form podcast series from source materials."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@main.command()
@click.option("--topic", required=True, help="Series topic title")
@click.option("--scope", required=True, help="What the series covers")
@click.option("--style", required=True, help="Style profile name (e.g. dan_carlin)")
@click.option("--episodes", type=int, default=10, help="Number of episodes")
@click.option("--duration", type=int, default=45, help="Episode duration in minutes")
@click.option("--sources", type=click.Path(exists=True), help="Source materials directory")
@click.option("--output", type=click.Path(), default="./output", help="Output directory")
@click.option("--model", default="claude-sonnet-4-20250514", help="Claude model to use")
@click.option(
    "--stop-after",
    type=click.Choice(
        ["research", "series_outline", "episode_outlines", "scripts", "voice", "audio"]
    ),
    help="Stop after this stage (for incremental review)",
)
def generate(
    topic: str,
    scope: str,
    style: str,
    episodes: int,
    duration: int,
    sources: str | None,
    output: str,
    model: str,
    stop_after: str | None,
) -> None:
    """Generate a podcast series end-to-end."""
    topic_spec = TopicSpec(
        title=topic,
        scope=scope,
        num_episodes=episodes,
        episode_duration_minutes=duration,
    )

    style_profile = load_style_profile(style)

    click.echo(f"Podcast AI — Generating '{topic}'")
    click.echo(f"  Style: {style_profile.display_name}")
    click.echo(f"  Episodes: {episodes} × {duration} min")
    click.echo(f"  Target: {topic_spec.total_words:,} words total")
    click.echo(f"  Model: {model}")
    click.echo(f"  Output: {output}")
    if stop_after:
        click.echo(f"  Stopping after: {stop_after}")
    click.echo()

    pipeline = Pipeline(
        topic=topic_spec,
        style=style_profile,
        output_dir=Path(output),
        sources_dir=Path(sources) if sources else None,
        model=model,
    )

    results = asyncio.run(pipeline.run(stop_after=stop_after))

    if "scripts" in results:
        scripts = results["scripts"]
        click.echo(f"\nGenerated {len(scripts)} episode scripts:")
        for script in scripts:
            click.echo(
                f"  Episode {script.episode_number}: {script.title} "
                f"({script.total_words} words, ~{script.estimated_duration_minutes:.0f} min)"
            )


@main.command()
@click.argument("style_name")
def show_style(style_name: str) -> None:
    """Show details of a style profile."""
    profile = load_style_profile(style_name)
    click.echo(f"Style: {profile.display_name}")
    click.echo(f"Description: {profile.description}")
    click.echo(f"\nTechniques ({len(profile.techniques)}):")
    for technique in profile.techniques:
        desc = profile.technique_descriptions.get(technique, "")
        line = f"  - {technique}: {desc[:80]}..." if len(desc) > 80 else f"  - {technique}: {desc}"
        click.echo(line)
    click.echo(f"\nExample excerpts: {len(profile.example_excerpts)}")
    click.echo(f"Words per minute: {profile.words_per_minute}")
    click.echo(f"Sections per episode: {profile.episode_structure.sections_per_episode}")
    click.echo(f"Words per section: {profile.episode_structure.words_per_section}")
