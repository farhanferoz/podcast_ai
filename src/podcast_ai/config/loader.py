"""Load and validate configuration files."""

from pathlib import Path

import yaml

from podcast_ai.models.style import StyleProfile

STYLES_DIR = Path(__file__).parent.parent.parent.parent / "styles"


def load_style_profile(name: str, styles_dir: Path | None = None) -> StyleProfile:
    """Load a style profile by name from the styles directory.

    Args:
        name: Profile name (e.g. 'dan_carlin'). Looks for '{name}.yaml'.
        styles_dir: Override the default styles directory.

    Returns:
        Validated StyleProfile instance.

    Raises:
        FileNotFoundError: If the profile YAML doesn't exist.
        ValueError: If the YAML is invalid.
    """
    dir_path = styles_dir or STYLES_DIR
    profile_path = dir_path / f"{name}.yaml"

    if not profile_path.exists():
        available = [p.stem for p in dir_path.glob("*.yaml")]
        raise FileNotFoundError(
            f"Style profile '{name}' not found at {profile_path}. "
            f"Available profiles: {available}"
        )

    with open(profile_path) as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid style profile: expected a YAML mapping, got {type(data)}")

    return StyleProfile(**data)
