import json

import pytest

from ngpu import check


def run(prompts=2, tokens=None, repeatable=True, set_name="chat", max_new=128):
    return dict(set=set_name, repeatable=repeatable, max_new_tokens=max_new,
                prompts=[dict(id=f"p{i}", prompt_ids=[i, i + 1]) for i in range(prompts)],
                tokens=tokens if tokens is not None else [[7, 8, 9] for _ in range(prompts)])


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "RESULTS", str(tmp_path))

    def write(name, data):
        path = tmp_path / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return str(path)

    for s in ("chat", "edit", "repeat"):
        write(f"bench-baseline-{s}.json", run(set_name=s))
        write(f"bench-ours-{s}.json", run(set_name=s))
    write.dir = tmp_path
    return write


def test_all_sets_identical(results):
    assert check.main([]) == 0


def test_token_mismatch_fails(results):
    results("bench-ours-chat.json", run(tokens=[[7, 8, 9], [7, 1, 9]]))
    assert check.main([]) == 1


@pytest.mark.parametrize("name", ["bench-ours-chat.json", "bench-baseline-chat.json"])
def test_not_repeatable_fails(results, name, capsys):
    results(name, run(repeatable=False))
    assert check.main([]) == 1
    assert "NOT REPEATABLE" in capsys.readouterr().out


def test_missing_repeatable_field_fails(results):
    data = run()
    del data["repeatable"]
    results("bench-ours-chat.json", data)
    assert check.main([]) == 1


def test_fewer_token_lists_is_not_comparable(results):
    results("bench-ours-chat.json", run(tokens=[[7, 8, 9]]))
    assert check.main([]) == 2


def test_different_max_new_tokens_is_not_comparable(results):
    results("bench-ours-chat.json", run(max_new=384))
    assert check.main([]) == 2


@pytest.mark.parametrize("gone", [["bench-ours-edit.json"], ["bench-baseline-edit.json"],
                                  ["bench-baseline-edit.json", "bench-ours-edit.json"]])
def test_set_without_results_is_not_success(results, gone, capsys):
    for name in gone:
        (results.dir / name).unlink()
    assert check.main([]) == 2
    assert "edit" in capsys.readouterr().out


def test_named_files_need_only_their_own_set(results):
    assert check.main([str(results.dir / "bench-ours-chat.json")]) == 0


def test_reference_can_be_another_run(results):
    k1 = results("bench-ours-chat-k1.json", run(tokens=[[7, 8, 9], [7, 1, 9]]))
    k8 = results("bench-ours-chat-k8.json", run(tokens=[[7, 8, 9], [7, 1, 9]]))
    assert check.main([k8]) == 1  # differs from upstream's
    assert check.main(["--ref", k1, k8]) == 0
    other = results("bench-ours-edit-k8.json", run(set_name="edit"))
    assert check.main(["--ref", k1, other]) == 2


def test_runs_of_other_models_are_not_compared_with_llamas(results):
    results("bench-qwen2.5-0.5b-chat-ours-k2.json", dict(run(prompts=1), model="qwen2.5-0.5b"))
    assert check.main([]) == 0
