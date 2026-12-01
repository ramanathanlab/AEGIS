"""Rule loading and formatting for assay-specific protocol validation.

Handles loading rules from rules.json and formatting them for LLM prompts.

Usage:
    from rules import RuleDatabase

    db = RuleDatabase("rules.json")
    print(db.assay_types)                 # ['serial_dilution', 'pcr_prep', ...]
    rules = db.get_rules("pcr_prep")      # List of rule dicts
    text = db.format_for_prompt()          # Formatted string for LLM
"""

import json
from pathlib import Path
from typing import Optional


class RuleDatabase:
    """Manages assay-specific rules for protocol validation.

    Loads rules from a JSON file and provides methods to query and
    format them for use in LLM prompts.

    Attributes:
        rules: Raw dict of assay_type -> assay definition.
        assay_types: List of supported assay type keys.
    """

    def __init__(self, rules_path: Optional[str] = None):
        """Load rules from JSON file.

        Args:
            rules_path: Path to rules.json. If None, looks in
                rules.json beside this package.
        """
        if rules_path is None:
            rules_path = Path(__file__).resolve().parent.parent / "rules.json"
        with open(rules_path) as f:
            self.rules = json.load(f)
        self.assay_types = list(self.rules.keys())

    def get_rules(self, assay_type: str) -> list:
        """Get rules for a specific assay type.

        Args:
            assay_type: One of the supported assay types.

        Returns:
            List of rule dicts with keys: id, name, category,
            severity, description, detection, failure_effect.

        Raises:
            KeyError: If assay_type is not found.
        """
        return self.rules[assay_type]["rules"]

    def get_assay_info(self, assay_type: str) -> dict:
        """Get full assay info including display name, description, applications.

        Args:
            assay_type: One of the supported assay types.

        Returns:
            Dict with keys: display_name, description, applications, rules.
        """
        return self.rules[assay_type]

    def get_all_rule_ids(self) -> list:
        """Get all rule IDs across all assay types.

        Returns:
            List of rule ID strings (e.g., ['SD-1', 'SD-2', ..., 'GT-1']).
        """
        ids = []
        for assay_type in self.assay_types:
            for rule in self.rules[assay_type]["rules"]:
                ids.append(rule["id"])
        return ids

    def format_for_prompt(self, assay_type: Optional[str] = None) -> str:
        """Format rules as readable text for LLM prompts.

        Args:
            assay_type: If provided, format only rules for this assay type.
                If None, format all rules.

        Returns:
            Formatted string with rule descriptions, detection methods,
            and failure effects.
        """
        if assay_type:
            assay_types = [assay_type]
        else:
            assay_types = self.assay_types

        sections = []
        for at in assay_types:
            info = self.rules[at]
            lines = [f"## {info['display_name']} ({at})"]
            lines.append(f"Description: {info['description']}")
            lines.append(f"Applications: {', '.join(info['applications'])}")
            lines.append("")
            for rule in info["rules"]:
                lines.append(f"### Rule {rule['id']}: {rule['name']}")
                lines.append(f"Category: {rule['category']}")
                lines.append(f"Severity: {rule['severity']}")
                lines.append(f"Description: {rule['description']}")
                lines.append(f"How to detect: {rule['detection']}")
                lines.append(f"Failure effect: {rule['failure_effect']}")
                lines.append("")
            sections.append("\n".join(lines))
        return "\n---\n\n".join(sections)

    def __repr__(self) -> str:
        total = sum(len(self.rules[at]["rules"]) for at in self.assay_types)
        return f"RuleDatabase({len(self.assay_types)} assay types, {total} rules)"
