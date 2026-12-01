"""Load the Layer 1 prompts from ``Layer1/prompts`` and fill their placeholders.

The prompt text lives in the .txt files, not in the Python source, so there is one
copy of each prompt and it is the one the models were sent. Placeholders are filled
by name rather than through ``str.format``, which would treat the literal braces of
the JSON schema as fields.
"""

from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load(name: str) -> str:
    """Read a prompt file.

    Args:
        name: File stem, e.g. ``llm_only_system_prompt``.

    Returns:
        The prompt text.

    Raises:
        FileNotFoundError: If no such prompt file exists.
    """
    path = PROMPTS_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"no prompt at {path}")
    return path.read_text()


def fill(template: str, **fields: str) -> str:
    """Substitute ``{name}`` placeholders in a prompt.

    Args:
        template: Prompt text containing ``{name}`` placeholders.
        **fields: Placeholder name to replacement text.

    Returns:
        The prompt with every given placeholder replaced.

    Raises:
        KeyError: If a placeholder named in ``fields`` is not in the template.
    """
    out = template
    for key, value in fields.items():
        token = "{" + key + "}"
        if token not in out:
            raise KeyError(f"{token} not in template")
        out = out.replace(token, value)
    return out
