import io
import json

import pytest

from app_core.dataset import DatasetError, MAX_ROWS, load_dataset, load_sample_dataset


def test_sample_dataset_loads_with_references():
    ds = load_sample_dataset()
    assert len(ds) >= 10 and ds.has_references
    assert list(ds.data.columns) == ["id", "question", "reference_answer"]


def test_csv_with_alias_columns():
    ds = load_dataset(b"Prompt,Answer\nWhat is 2+2?,4\nCapital of France?,Paris", "x.csv")
    assert list(ds.data["question"]) == ["What is 2+2?", "Capital of France?"]
    assert ds.reference_count == 2


def test_json_list_of_objects_and_wrapped_and_strings():
    rows = [{"question": "A?", "reference_answer": "a"}, {"question": "B?"}]
    assert len(load_dataset(json.dumps(rows).encode(), "d.json")) == 2
    assert len(load_dataset(json.dumps({"data": rows}).encode(), "d.json")) == 2
    ds = load_dataset(b'["Only a question?"]', "d.json")
    assert not ds.has_references and ds.warnings


def test_file_like_upload_object():
    buf = io.BytesIO(b"question\nHello?")
    buf.name = "up.csv"
    assert len(load_dataset(buf)) == 1


def test_blank_and_duplicate_questions_removed_with_warnings():
    ds = load_dataset(b"question,reference\nA?,a\n,b\nA?,c\nB?,", "d.csv")
    assert list(ds.data["question"]) == ["A?", "B?"]
    assert any("empty" in w for w in ds.warnings) and any("duplicate" in w for w in ds.warnings)
    assert any("no reference" in w.lower() for w in ds.warnings)


@pytest.mark.parametrize("name,raw,fragment", [
    ("d.txt", b"x", "Unsupported"),
    ("d.csv", b"", "empty"),
    ("d.csv", b"foo,bar\n1,2", "question column"),
    ("d.json", b"{bad", "Invalid JSON"),
    ("d.json", b"[]", "non-empty"),
    ("d.json", b'{"a": 1}', "list"),
    ("d.json", b"[1, 2]", "object"),
    ("d.csv", b"question\n,\n,", "No usable rows"),
])
def test_invalid_files_raise_clear_errors(name, raw, fragment):
    with pytest.raises(DatasetError) as exc:
        load_dataset(raw, name)
    assert fragment.lower() in str(exc.value).lower()


def test_missing_path_and_large_dataset_truncation(tmp_path):
    with pytest.raises(DatasetError):
        load_dataset(tmp_path / "nope.csv")
    big = "question\n" + "\n".join(f"Q{i}?" for i in range(MAX_ROWS + 20))
    ds = load_dataset(big.encode(), "big.csv")
    assert len(ds) == MAX_ROWS and any("truncated" in w for w in ds.warnings)


def test_non_utf8_file_is_decoded():
    ds = load_dataset("question\nCaf\u00e9?".encode("cp1252"), "c.csv")
    assert "Caf" in ds.data["question"][0]
