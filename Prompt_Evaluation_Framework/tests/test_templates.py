import pytest

from app_core.templates import (
    DEFAULT_TEMPLATES, PromptTemplate, TemplateError, TemplateManager, compare_templates, diff_templates,
)


def test_render_replaces_question():
    t = PromptTemplate("t", "Q: {{question}}")
    assert t.render("Why?") == "Q: Why?"


def test_dynamic_variables_defaults_and_overrides():
    t = PromptTemplate("t", "As {{role}}: {{ question }}", defaults={"role": "a chef"})
    assert t.variables == ["role", "question"]
    assert t.render("Hi") == "As a chef: Hi"
    assert t.render("Hi", role="a pilot") == "As a pilot: Hi"


def test_variables_in_system_prompt_are_rendered():
    t = PromptTemplate("t", "{{question}}", system_prompt="You are {{role}}.", defaults={"role": "kind"})
    assert t.render_system() == "You are kind."


def test_question_text_with_braces_is_not_reinterpreted():
    t = PromptTemplate("t", "{{question}}")
    assert t.render("What is {{role}}?") == "What is {{role}}?"


def test_missing_variable_raises():
    t = PromptTemplate("t", "{{question}} {{x}}")
    with pytest.raises(TemplateError):
        t.render("q")


@pytest.mark.parametrize("tpl,fragment", [
    (PromptTemplate("", "{{question}}"), "name"),
    (PromptTemplate("a", ""), "empty"),
    (PromptTemplate("a", "no variable here"), "{{question}}"),
    (PromptTemplate("a", "{{question}} {{other}}"), "default"),
    (PromptTemplate("a", "{{question}} {{reference}}"), "reserved"),
    (PromptTemplate("a", "{{question}} {{bad"), "Malformed"),
])
def test_validation_errors(tpl, fragment):
    errors = " ".join(tpl.validate())
    assert fragment.lower() in errors.lower()


def test_default_templates_are_all_valid():
    assert len(DEFAULT_TEMPLATES) >= 5
    assert all(t.is_valid() for t in DEFAULT_TEMPLATES)


def test_manager_crud_and_persistence(tmp_path):
    path = tmp_path / "t.json"
    mgr = TemplateManager(path)
    start = len(mgr.names())
    mgr.create(PromptTemplate("Mine", "Hi {{question}}", "desc"))
    assert "Mine" in mgr.names()
    mgr.update("Mine", PromptTemplate("Renamed", "Yo {{question}}"))
    assert "Renamed" in mgr.names() and "Mine" not in mgr.names()
    mgr.duplicate("Renamed")
    assert "Renamed (copy)" in mgr.names()
    mgr.delete("Renamed (copy)")
    reloaded = TemplateManager(path)  # persisted to disk
    assert reloaded.get("Renamed").template == "Yo {{question}}"
    assert len(reloaded.names()) == start + 1


def test_manager_rejects_duplicates_invalid_and_unknown(tmp_path):
    mgr = TemplateManager(tmp_path / "t.json")
    with pytest.raises(TemplateError):
        mgr.create(PromptTemplate("Basic Direct", "{{question}}"))
    with pytest.raises(TemplateError):
        mgr.create(PromptTemplate("bad", "no vars"))
    with pytest.raises(TemplateError):
        mgr.delete("ghost")


def test_corrupt_file_falls_back_to_defaults(tmp_path):
    path = tmp_path / "t.json"
    path.write_text("{not json", encoding="utf-8")
    assert len(TemplateManager(path).names()) >= 5


def test_import_export_roundtrip(tmp_path):
    a = TemplateManager(tmp_path / "a.json")
    b = TemplateManager(tmp_path / "b.json", seed_defaults=False)
    assert b.import_json(a.export_json()) == len(a.names())
    with pytest.raises(TemplateError):
        b.import_json("[1, 2]")


def test_compare_and_diff():
    a, b = DEFAULT_TEMPLATES[0], DEFAULT_TEMPLATES[1]
    info = compare_templates(a, b, "Q?")
    assert info["length_words"][b.name] > info["length_words"][a.name]
    assert "---" in diff_templates(a, b)
    assert diff_templates(a, a) == "Templates are identical."
