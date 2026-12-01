"""LLM-based protocol validator for OT-2 liquid handling protocols.

Uses structured assay rules + LLM reasoning to detect protocol-level bugs
that syntax checkers miss.

Usage:
    from rules import RuleDatabase
    from validator import ProtocolValidator

    db = RuleDatabase()
    validator = ProtocolValidator(db)
    result = validator.validate("path/to/protocol.py")
    print(result)
"""

import json
import os
from pathlib import Path
from typing import Optional

import prompts
from rules import RuleDatabase


SYSTEM_PROMPT = prompts.load("hybrid_ablation_system_prompt").rstrip("\n")
USER_PROMPT_TEMPLATE = prompts.load("hybrid_ablation_user_prompt").rstrip("\n")


class ProtocolValidator:
    """Validates OT-2 protocols against assay-specific rules using an LLM.

    Attributes:
        rule_db: RuleDatabase instance with loaded rules.
        model: Model name to use for validation.
        provider: "anthropic" or "openai".
        client: API client.
    """

    # OpenAI models use this prefix
    OPENAI_PREFIXES = ("gpt-", "o1", "o3", "o4")
    # Reasoning models need max_completion_tokens instead of max_tokens
    REASONING_PREFIXES = ("o1", "o3", "o4")
    # NVIDIA NIM (Nemotron etc.) is OpenAI-compatible at this endpoint.
    NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"

    def __init__(self, rule_db: RuleDatabase,
                 model: str = "claude-4-sonnet-20250514",
                 api_key: Optional[str] = None,
                 system_prompt: Optional[str] = None,
                 user_template: Optional[str] = None):
        """Initialize the validator.

        Args:
            rule_db: RuleDatabase instance with loaded rules.
            model: Model ID. Supports Anthropic (claude-*) and OpenAI (gpt-*).
                Default: Claude 4 Sonnet.
            api_key: API key. If None, reads from ANTHROPIC_API_KEY or
                OPENAI_API_KEY environment variable based on model prefix.
            system_prompt: Override the system prompt. Defaults to SYSTEM_PROMPT.
                Used by the external-injection arms, which differ from the
                benchmark only in their prompt.
            user_template: Override the user prompt template. Must contain
                {api_reference} and {protocol_code}; {rules_text} is optional,
                and is omitted for the rules-free arm.
        """
        self.rule_db = rule_db
        self.model = model
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self.user_template = user_template or USER_PROMPT_TEMPLATE
        # Populated after each successful _call_llm with token usage from the
        # provider's response. Shape: {"input_tokens": int, "output_tokens": int,
        # "provider": "anthropic" | "openai"}.
        self.last_call_usage: dict = {}
        # Raw text of the most recent response, kept so callers can archive the
        # unparsed reply and detect truncation.
        self.last_raw_response: str = ""

        if model.startswith("nvidia/") or "nemotron" in model.lower():
            # NVIDIA NIM (e.g. Nemotron) — OpenAI-compatible API. Uses the same
            # chat.completions path as OpenAI; only the endpoint + key differ.
            self.provider = "openai"
            import openai
            self.client = openai.OpenAI(
                api_key=api_key or os.environ.get("NVIDIA_API_KEY"),
                base_url=self.NVIDIA_BASE_URL)
        elif any(model.startswith(p) for p in self.OPENAI_PREFIXES):
            self.provider = "openai"
            import openai
            self.client = openai.OpenAI(api_key=api_key)
        else:
            self.provider = "anthropic"
            import anthropic
            self.client = anthropic.Anthropic(api_key=api_key)

        api_ref_path = Path(__file__).resolve().parent.parent / "opentrons_api_reference.md"
        if api_ref_path.exists():
            self.api_reference = api_ref_path.read_text()
        else:
            self.api_reference = ""

    def validate(self, protocol_path: str) -> dict:
        """Validate a single protocol file.

        Args:
            protocol_path: Path to an OT-2 .py protocol file.

        Returns:
            Dict with keys: assay_type, assay_confidence, assay_reasoning,
            rules_checked (list), summary (dict with verdict).
            Also includes _file and _is_buggy metadata.
        """
        protocol_path = Path(protocol_path)
        code = protocol_path.read_text()

        user_prompt = self.build_user_prompt(code)

        text = self._call_llm(user_prompt)
        result = self._parse_response(text)

        result["_file"] = str(protocol_path)
        result["_is_buggy"] = "buggy" in str(protocol_path)

        return result

    def validate_code(self, code: str) -> dict:
        """Validate protocol code directly (without a file).

        Args:
            code: OT-2 protocol Python source code as a string.

        Returns:
            Dict with validation results (same format as validate()).
        """
        user_prompt = self.build_user_prompt(code)
        text = self._call_llm(user_prompt)
        return self._parse_response(text)

    def build_user_prompt(self, code: str) -> str:
        """Fill the user template for one protocol.

        {rules_text} is supplied only when the template asks for it, so the
        same code path serves the rules-free arm.

        Args:
            code: OT-2 protocol Python source code as a string.

        Returns:
            The user message exactly as it will be sent.
        """
        fields = {"api_reference": self.api_reference, "protocol_code": code}
        if "{rules_text}" in self.user_template:
            fields["rules_text"] = self.rule_db.format_for_prompt()
        return prompts.fill(self.user_template, **fields)

    def _call_llm(self, user_prompt: str) -> str:
        """Call the LLM and return the response text.

        Args:
            user_prompt: The formatted user prompt.

        Returns:
            Raw text response from the LLM.
        """
        if self.provider == "openai":
            is_reasoning = any(self.model.startswith(p)
                               for p in self.REASONING_PREFIXES)
            is_nvidia = (self.model.startswith("nvidia/")
                         or "nemotron" in self.model.lower())
            kwargs = {
                "model": self.model,
                "messages": [
                    {"role": "developer" if is_reasoning else "system",
                     "content": self.system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if is_nvidia:
                # NVIDIA Nemotron (OpenAI-compatible). Thinking is OFF: it makes
                # each call ~0.5s instead of minutes, and matches the non-reasoning
                # frontier baselines (GPT-4o/Opus/Sonnet) it is compared against.
                kwargs["max_tokens"] = 4096
                kwargs["temperature"] = 0.6
                kwargs["top_p"] = 0.95
                kwargs["extra_body"] = {
                    "chat_template_kwargs": {"enable_thinking": False}}
            elif is_reasoning:
                # Reasoning models require max_completion_tokens. Older openai
                # SDKs (< 1.45) reject it as an unknown keyword, so send it in
                # extra_body, which is passed straight through to the request.
                try:
                    import openai as _openai
                    _ver = tuple(int(x) for x in
                                 _openai.__version__.split(".")[:2])
                except Exception:
                    _ver = (0, 0)
                if _ver >= (1, 45):
                    kwargs["max_completion_tokens"] = 16384
                else:
                    kwargs["extra_body"] = {
                        "max_completion_tokens": 16384}
            else:
                kwargs["max_tokens"] = 4096
            response = self.client.chat.completions.create(**kwargs)
            u = response.usage
            self.last_call_usage = {
                "input_tokens": getattr(u, "prompt_tokens", 0),
                "output_tokens": getattr(u, "completion_tokens", 0),
                "provider": "openai",
            }
            self.last_raw_response = (
                response.choices[0].message.content or "").strip()
            return self.last_raw_response
        else:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=self.system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            u = response.usage
            self.last_call_usage = {
                "input_tokens": getattr(u, "input_tokens", 0),
                "output_tokens": getattr(u, "output_tokens", 0),
                "provider": "anthropic",
            }
            self.last_raw_response = response.content[0].text.strip()
            return self.last_raw_response

    def _parse_response(self, text: str) -> dict:
        """Parse the LLM JSON response, handling markdown code blocks.

        Args:
            text: Raw text from LLM response.

        Returns:
            Parsed dict.

        Raises:
            ValueError: If response cannot be parsed as JSON.
        """
        if "```" in text:
            lines = text.split("\n")
            json_lines = []
            in_block = False
            for line in lines:
                if line.strip().startswith("```"):
                    in_block = not in_block
                    continue
                json_lines.append(line)
            text = "\n".join(json_lines)

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(text[start:end])
            raise ValueError(
                f"Could not parse LLM response as JSON:\n{text[:500]}"
            )
