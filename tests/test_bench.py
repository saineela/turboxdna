import pytest

from ngpu import bench
from ngpu.bench import load_set, parse_power_mode, result_name, tok_per_s
from ngpu.check import first_mismatch


def test_tok_per_s():
    assert tok_per_s(160, 2.0) == 80.0


def test_tok_per_s_rejects_no_time():
    with pytest.raises(ValueError):
        tok_per_s(10, 0.0)


@pytest.mark.parametrize("ref, got, at", [
    ([1, 2, 3], [1, 2, 3], None),
    ([1, 2, 3], [1, 9, 3], 1),
    ([1, 2], [1], 1),
    ([1], [1, 2], 1),
])
def test_first_mismatch(ref, got, at):
    assert first_mismatch(ref, got) == at


def test_result_name_keeps_the_reference_for_untuned_runs():
    assert result_name("baseline", "chat", False, []) == "bench-baseline-chat.json"
    assert result_name("baseline", "chat", True, []) == "bench-baseline-chat-spec.json"


def test_result_name_names_the_drafter():
    assert result_name("ours", "edit", False, [], 8) == "bench-ours-edit-k8.json"
    assert result_name("ours", "edit", False, [], 8, "eagle3") == "bench-ours-edit-k8-eagle3.json"


@pytest.mark.parametrize("argv", [["--drafter", "eagle3"], ["--verify-k", "1", "--drafter", "eagle3"],
                                  ["--verify-k", "8", "--drafter", "eagle3", "--head-threads", "5"]])
def test_drafter_needs_a_verify_pass_and_few_threads(argv):
    with pytest.raises(SystemExit):
        bench.main(["--engine", "ours", "--set", "chat", *argv])


@pytest.mark.parametrize("spec", [False, True])
def test_result_name_of_a_tuned_run_never_is_the_reference(spec):
    name = result_name("baseline", "chat", spec, ["in_depth=2", "split_w2=4,4"])
    assert name == f"bench-baseline-chat{'-spec' if spec else ''}-tune-in_depth=2_split_w2=4,4.json"


def test_max_new_tokens_per_set():
    assert [load_set(s)[1] for s in ("chat", "edit", "repeat")] == [128, 384, 128]


def test_parse_power_mode():
    assert parse_power_mode("Platform\n  Power Mode             : Default \n  Total Columns : 5\n") == "Default"
    assert parse_power_mode("nothing here") is None


def test_sampler_kill_while_starting(tmp_path, monkeypatch):
    slow = tmp_path / "slow.py"
    slow.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    monkeypatch.setattr(bench, "SAMPLER", str(slow))
    s = bench.PowerSampler()  # returns at once, so the caller can register it before waiting for it
    s.kill()
    assert s.proc.poll() is not None


def test_result_name_of_the_k_row_engine():
    assert result_name("ours", "edit", False, [], 8) == "bench-ours-edit-k8.json"


@pytest.mark.parametrize("extra", [["--engine", "baseline"], ["--engine", "ours", "--spec"], ["--engine", "ours", "--tune", "sexp=1"]])
def test_verify_k_is_for_the_k_row_engine_only(extra):
    with pytest.raises(SystemExit):
        bench.main(["--set", "chat", "--verify-k", "8", *extra])


# ---- --model ----
@pytest.fixture
def pick_engine(monkeypatch):
    """--model finds this choice; taking the NPU lock is an error"""
    from ngpu import models, npu_lock

    def use(engine, k, head):
        monkeypatch.setattr(models, "choose", lambda d, tmax=4096: models.Choice(engine, k, (), 1.0, 0.2, 5.5, head))

    monkeypatch.setattr(npu_lock, "acquire", lambda: pytest.fail("the NPU lock was taken"))
    use("rows2", 2, False)
    return use


def test_result_name_with_a_model():
    assert result_name("ours", "edit", False, [], 2, model="qwen2.5-0.5b") == "bench-qwen2.5-0.5b-edit-ours-k2.json"
    assert result_name("ours", "edit", False, [], 8, "eagle3", "llama") == "bench-llama-edit-ours-k8-eagle3.json"


@pytest.mark.parametrize("extra", [["--model", "m", "--engine", "baseline"], ["--model", "m", "--verify-k", "2"],
                                   ["--model", "m", "--spec"], ["--model", "m", "--tune", "sexp=1"],
                                   ["--model", "m", "--drafter", "eagle3"], ["--engine", "ours", "--plain"], []])
def test_excluded_combinations(pick_engine, extra, capsys):
    with pytest.raises(SystemExit) as e:
        bench.main(["--set", "chat", *extra])
    assert e.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_eagle3_needs_guesses(pick_engine):
    pick_engine("krow", 8, True)
    with pytest.raises(SystemExit):
        bench.main(["--set", "chat", "--model", "m", "--drafter", "eagle3", "--plain"])


def test_refused_model(monkeypatch, tmp_path, capsys):
    from ngpu import npu_lock
    monkeypatch.setattr(npu_lock, "acquire", lambda: pytest.fail("the NPU lock was taken"))
    assert bench.main(["--set", "chat", "--model", str(tmp_path)]) == 2
    assert "config.json" in capsys.readouterr().out
