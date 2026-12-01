from __future__ import annotations

import anthropic
import base64
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional, Tuple


PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_prompt(name: str) -> str:
    """Read a prompt file from ``Layer2/prompts`` by its stem."""
    path = PROMPTS_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"no prompt at {path}")
    return path.read_text()


def fill_prompt(template: str, **fields: str) -> str:
    """Substitute ``{name}`` placeholders by name, not through ``str.format``."""
    out = template
    for key, value in fields.items():
        token = "{" + key + "}"
        if token not in out:
            raise KeyError(f"{token} not in template")
        out = out.replace(token, value)
    return out


class FailureType(Enum):
    NONE = "none"
    TIP_PICKUP_FAIL = "tip_pickup_fail"
    AIR_BUBBLE = "air_bubble"
    NO_ASPIRATE = "no_aspirate"
    PARTIAL_DISPENSE = "partial_dispense"
    NO_DISPENSE = "no_dispense"
    UNKNOWN = "unknown"


@dataclass
class DetectionResult:
    passed: bool
    failure_type: FailureType
    confidence: str
    reasoning: str
    should_stop: bool

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "failure_type": self.failure_type.value,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "should_stop": self.should_stop
        }


class VLMDetector:

    def __init__(self, model: str = "claude-opus-4-7"):
        """Opus by default: in these runs Sonnet reported fluid in empty tips."""
        self.client = anthropic.Anthropic()
        self.model = model

    def _encode_image(self, image_path: Path) -> Tuple[str, str]:
        """Encode one image for the API as (base64_data, media_type)."""
        suffix = image_path.suffix.lower()
        media_types = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
            ".webp": "image/webp"
        }
        media_type = media_types.get(suffix, "image/jpeg")

        with open(image_path, "rb") as f:
            data = base64.standard_b64encode(f.read()).decode("utf-8")

        return data, media_type

    def check_dispense_trajectory(
        self,
        frame_paths: list,
        dispensed_volume: float,
        pipette_type: str = "p1000",
        well: str = "unknown",
        reagent_color: str = "red",
    ) -> DetectionResult:
        """Judge one well from its four frames in order, in a single call."""
        if len(frame_paths) < 4:
            raise ValueError(f"need 4 frames, got {len(frame_paths)}")

        image_blocks = []
        for i, p in enumerate(frame_paths[:4], start=1):
            data, media_type = self._encode_image(p)
            image_blocks.append({"type": "text", "text": f"Frame {i}:"})
            image_blocks.append({
                "type": "image",
                "source": {"type": "base64", "media_type": media_type, "data": data},
            })

        color_lower = str(reagent_color).strip().lower()
        if color_lower in {"water", "transparent", "clear", "colorless"}:
            reagent_desc = (
                "TRANSPARENT WATER (colorless). The tip is also transparent plastic, "
                "so a tip containing water often looks IDENTICAL to an empty tip from "
                "the side. Look for indirect signs: a curved meniscus at the bottom of "
                "the tip, light refraction at the air/water interface, a hanging "
                "droplet at the tip exit, or wetting marks. If you cannot reliably "
                "confirm fluid is present or absent, set confidence to \"low\"."
            )
            fluid_visible_phrase = "fluid visible (refraction / meniscus / wetting)"
            fluid_column_phrase = "any visible water meniscus or refraction in the tip column"
        else:
            reagent_desc = (
                f"{reagent_color.upper()} dye. The tip is transparent plastic, so any "
                f"liquid inside the tip is clearly visible as a {color_lower} column."
            )
            fluid_visible_phrase = f"{color_lower} fluid visible"
            fluid_column_phrase = f"a visible {color_lower} column"
        is_multi = "multi" in str(pipette_type).lower()
        multi_note = (
            "\n\nIMPORTANT — 8-CHANNEL PIPETTE: you are looking at a ROW OF 8 plastic "
            "cone tips side by side, NOT a single tip. Everywhere below that says \"the "
            "tip\", read it as \"the bank of 8 tips\". \"A tip is attached\" means the "
            "row of 8 cones hangs below the metal body (tip_pickup_fail = the row is "
            "missing / only bare metal nozzles visible). Judge fluid state on the row as "
            "a whole: our failures are UNIFORM across all 8 tips, so if the bank retains "
            "visible fluid after dispense it is partial_dispense/no_dispense, and if it "
            "never fills it is no_aspirate. "
            "CRITICAL — judge ONLY the fluid INSIDE THE TIPS across all 4 frames; do NOT "
            "look at the destination well plate below. The wells may already hold dye from "
            "earlier columns, which is NOT evidence that THIS column's transfer worked. "
            "Inspect the tips right after aspirate (the EARLY frames): they MUST show a "
            "colored fluid column there. If the tips are empty/clear right after aspirate "
            "when they should be full, that is no_aspirate (FAIL) — even if the tips are "
            "also empty after dispense and the wells look filled."
            if is_multi else ""
        )
        prompt = fill_prompt(
            load_prompt("trajectory_user_prompt"),
            dispensed_volume=str(dispensed_volume),
            fluid_column_phrase=str(fluid_column_phrase),
            fluid_visible_phrase=str(fluid_visible_phrase),
            multi_note=str(multi_note),
            pipette_type=str(pipette_type),
            reagent_desc=str(reagent_desc),
            well=str(well))

        image_blocks.append({"type": "text", "text": prompt})

        response = self.client.messages.create(
            model=self.model,
            max_tokens=1000,
            messages=[
                {"role": "user", "content": image_blocks},
            ],
        )

        return self._parse_response(response.content[0].text)

    def _parse_response(self, response_text: str) -> DetectionResult:
        """Parse the model's reply, passing with low confidence if it will not parse."""
        text = response_text.strip()
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]

        try:
            data = json.loads(text)
            failure_type = FailureType(data.get("failure_type", "none"))
            return DetectionResult(
                passed=data.get("passed", True),
                failure_type=failure_type,
                confidence=data.get("confidence", "low"),
                reasoning=data.get("reasoning", ""),
                should_stop=data.get("should_stop", False)
            )
        except (json.JSONDecodeError, ValueError) as e:
            return DetectionResult(
                passed=True,
                failure_type=FailureType.UNKNOWN,
                confidence="low",
                reasoning=f"Failed to parse response: {response_text[:100]}",
                should_stop=False
            )
