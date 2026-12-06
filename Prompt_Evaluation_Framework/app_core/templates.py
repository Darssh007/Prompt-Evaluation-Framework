"""Prompt template management: rendering, validation, persistence, comparison."""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from utils.helpers import TEMPLATES_PATH

VARIABLE_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
REQUIRED_VARIABLE = "question"
RESERVED_VARIABLES = {"reference"}  # would leak the answer key into the prompt
MAX_TEMPLATE_CHARS = 8000


class TemplateError(ValueError):
    """Raised for invalid templates or rendering problems."""


@dataclass
class PromptTemplate:
    """A reusable prompt configuration.

    Variables are written as ``{{name}}``. ``question`` is always supplied by
    the evaluation run; any other variable needs a default value.
    """

    name: str
    template: str
    description: str = ""
    system_prompt: str = "You are a helpful assistant."
    defaults: Dict[str, str] = field(default_factory=dict)

    @property
    def variables(self) -> List[str]:
        seen: List[str] = []
        for text in (self.template, self.system_prompt):
            for match in VARIABLE_RE.findall(text or ""):
                if match not in seen:
                    seen.append(match)
        return seen

    def validate(self) -> List[str]:
        """Return a list of error messages (empty list means valid)."""
        errors: List[str] = []
        if not (self.name or "").strip():
            errors.append("Template name must not be empty.")
        elif len(self.name) > 60:
            errors.append("Template name must be at most 60 characters.")
        if not (self.template or "").strip():
            errors.append("Template text must not be empty.")
            return errors
        if len(self.template) > MAX_TEMPLATE_CHARS:
            errors.append(f"Template text is longer than {MAX_TEMPLATE_CHARS} characters.")
        stripped = VARIABLE_RE.sub("", self.template + (self.system_prompt or ""))
        if stripped.count("{{") != stripped.count("}}") or "{{" in stripped or "}}" in stripped:
            errors.append("Malformed variable placeholder: use {{variable_name}} with a valid identifier.")
        if REQUIRED_VARIABLE not in VARIABLE_RE.findall(self.template):
            errors.append("The template must contain the {{question}} variable.")
        for var in self.variables:
            if var in RESERVED_VARIABLES:
                errors.append(f"{{{{{var}}}}} is reserved: using it would leak the reference answer to the model.")
            elif var != REQUIRED_VARIABLE and var not in self.defaults:
                errors.append(f"Variable {{{{{var}}}}} needs a default value.")
        for key in self.defaults:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(key)):
                errors.append(f"Invalid default variable name: {key!r}.")
        return errors

    def is_valid(self) -> bool:
        return not self.validate()

    def render(self, question: str, **overrides: str) -> str:
        """Render the user prompt for ``question``; raises TemplateError if invalid."""
        return self._substitute(self.template, question, overrides)

    def render_system(self, question: str = "", **overrides: str) -> str:
        return self._substitute(self.system_prompt or "", question, overrides)

    def _substitute(self, text: str, question: str, overrides: Dict[str, str]) -> str:
        values = {**self.defaults, **{k: str(v) for k, v in overrides.items()}, REQUIRED_VARIABLE: str(question)}

        def repl(match: "re.Match[str]") -> str:
            var = match.group(1)
            if var in RESERVED_VARIABLES:
                raise TemplateError(f"Variable '{var}' is reserved and cannot be used in prompts.")
            if var not in values:
                raise TemplateError(f"No value provided for variable '{var}'.")
            return values[var]

        return VARIABLE_RE.sub(repl, text)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PromptTemplate":
        if not isinstance(data, dict):
            raise TemplateError("Template entry must be an object.")
        try:
            return cls(
                name=str(data["name"]).strip(),
                template=str(data["template"]),
                description=str(data.get("description", "")),
                system_prompt=str(data.get("system_prompt", "You are a helpful assistant.")),
                defaults={str(k): str(v) for k, v in dict(data.get("defaults", {})).items()},
            )
        except KeyError as exc:
            raise TemplateError(f"Template is missing required field {exc}.") from exc


DEFAULT_TEMPLATES: List[PromptTemplate] = [
    PromptTemplate(
        name="Basic Direct",
        description="Plain question with no extra guidance (baseline).",
        system_prompt="You are a helpful assistant.",
        template="{{question}}",
    ),
    PromptTemplate(
        name="Concise Answer",
        description="Asks for a brief, to-the-point answer.",
        system_prompt="You are a precise assistant who answers briefly.",
        template="Answer the following question in one or two sentences, with no filler.\n\nQuestion: {{question}}",
    ),
    PromptTemplate(
        name="Step-by-Step Explainer",
        description="Encourages structured, step-by-step explanations.",
        system_prompt="You are a patient teacher.",
        template="Explain the answer to the question below step by step in clear, numbered points.\n\nQuestion: {{question}}",
    ),
    PromptTemplate(
        name="Expert Persona",
        description="Role-play prompt with a configurable expert role and audience.",
        system_prompt="You are {{role}}. Be accurate and say so when you are unsure.",
        template="Answer for {{audience}}. Be thorough but well organised.\n\nQuestion: {{question}}",
        defaults={"role": "a senior subject-matter expert", "audience": "an intelligent non-specialist"},
    ),
    PromptTemplate(
        name="Structured Format",
        description="Requests a fixed answer structure: summary, details, example.",
        system_prompt="You are a helpful assistant that follows output formats exactly.",
        template=(
            "Question: {{question}}\n\nRespond using exactly this format:\n"
            "Summary: <one sentence>\nDetails: <2-4 sentences>\nExample: <one short example>"
        ),
    ),
]


class TemplateManager:
    """CRUD operations for templates with JSON persistence."""

    def __init__(self, path: Optional[Path] = None, seed_defaults: bool = True):
        self.path = Path(path) if path else TEMPLATES_PATH
        self._templates: Dict[str, PromptTemplate] = {}
        self.load(seed_defaults=seed_defaults)

    # -- persistence ---------------------------------------------------
    def load(self, seed_defaults: bool = True) -> None:
        self._templates = {}
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                items = raw["templates"] if isinstance(raw, dict) else raw
                for item in items:
                    tpl = PromptTemplate.from_dict(item)
                    self._templates[tpl.name] = tpl
            except (OSError, ValueError, KeyError, TypeError):
                self._templates = {}  # corrupt file: fall back to defaults below
        if not self._templates and seed_defaults:
            for tpl in DEFAULT_TEMPLATES:
                self._templates[tpl.name] = PromptTemplate.from_dict(tpl.to_dict())
            self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"templates": [t.to_dict() for t in self._templates.values()]}
        self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # -- CRUD ----------------------------------------------------------
    def names(self) -> List[str]:
        return list(self._templates)

    def all(self) -> List[PromptTemplate]:
        return list(self._templates.values())

    def get(self, name: str) -> PromptTemplate:
        try:
            return self._templates[name]
        except KeyError as exc:
            raise TemplateError(f"Template '{name}' does not exist.") from exc

    def create(self, template: PromptTemplate) -> PromptTemplate:
        self._require_valid(template)
        if template.name in self._templates:
            raise TemplateError(f"A template named '{template.name}' already exists.")
        self._templates[template.name] = template
        self.save()
        return template

    def update(self, old_name: str, template: PromptTemplate) -> PromptTemplate:
        self.get(old_name)
        self._require_valid(template)
        if template.name != old_name and template.name in self._templates:
            raise TemplateError(f"A template named '{template.name}' already exists.")
        rebuilt: Dict[str, PromptTemplate] = {}
        for name, tpl in self._templates.items():  # keep original ordering
            if name == old_name:
                rebuilt[template.name] = template
            else:
                rebuilt[name] = tpl
        self._templates = rebuilt
        self.save()
        return template

    def delete(self, name: str) -> None:
        self.get(name)
        del self._templates[name]
        self.save()

    def duplicate(self, name: str) -> PromptTemplate:
        source = self.get(name)
        new_name, i = f"{source.name} (copy)", 2
        while new_name in self._templates:
            new_name, i = f"{source.name} (copy {i})", i + 1
        clone = PromptTemplate.from_dict({**source.to_dict(), "name": new_name})
        return self.create(clone)

    def export_json(self) -> str:
        return json.dumps({"templates": [t.to_dict() for t in self.all()]}, indent=2, ensure_ascii=False)

    def import_json(self, text: str, overwrite: bool = False) -> int:
        """Import templates from JSON text; returns the number imported."""
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise TemplateError(f"Invalid JSON: {exc}") from exc
        items = raw.get("templates") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            raise TemplateError("Expected a list of templates or an object with a 'templates' list.")
        count = 0
        for item in items:
            tpl = PromptTemplate.from_dict(item)
            self._require_valid(tpl)
            if tpl.name in self._templates and not overwrite:
                continue
            self._templates[tpl.name] = tpl
            count += 1
        self.save()
        return count

    @staticmethod
    def _require_valid(template: PromptTemplate) -> None:
        errors = template.validate()
        if errors:
            raise TemplateError(" ".join(errors))


def diff_templates(a: PromptTemplate, b: PromptTemplate) -> str:
    """Unified text diff between two templates (system prompt + template body)."""
    def lines(t: PromptTemplate) -> List[str]:
        return [f"[system] {t.system_prompt}", "[template]", *t.template.splitlines()]

    return "\n".join(
        difflib.unified_diff(lines(a), lines(b), fromfile=a.name, tofile=b.name, lineterm="")
    ) or "Templates are identical."


def compare_templates(a: PromptTemplate, b: PromptTemplate, question: str = "Example question?") -> dict:
    """Structured side-by-side comparison of two templates."""
    ra, rb = a.render(question), b.render(question)
    return {
        "variables": {a.name: a.variables, b.name: b.variables},
        "length_chars": {a.name: len(ra), b.name: len(rb)},
        "length_words": {a.name: len(ra.split()), b.name: len(rb.split())},
        "shared_variables": sorted(set(a.variables) & set(b.variables)),
        "diff": diff_templates(a, b),
    }
