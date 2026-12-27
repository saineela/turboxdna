import json

import pytest

from ngpu import gate

KS = (1, 2, 4, 8)
READ = {k: 0.13 for k in KS}


def result(k, ms, /, **changes):
    hashes = [f"row{t}" for t in range(k)]
    return dict(k=k, part="full", npu_power_mode="Default", repeats=20, median_ms=ms, weight_mb=636.9, host_read_ms=0.13,
                row_hashes=hashes, data_check="ok", source=gate.source_tag(), written="2026-12-27T10:00:00") | changes


def write(folder, times, changes={}):
    for k, ms in times.items():
        (folder / f"probe-krow-full-k{k}.json").write_text(json.dumps(result(k, ms, **changes.get(k, {}))))


# the slowest one-row pass that still leaves the decode in use its attention and norms; follows gate.BASE_NPU_MS
SLOWEST = gate.BASE_NPU_MS - min(gate.ROW_COST)
FAST = {1: SLOWEST - 0.1, 2: 18.6, 4: 18.6, 8: 18.6}


def test_pass_time_adds_every_part():
    # 20 ms matrices, 8 rows x 1.6 ms, 5 ms host, 7 extra rows x 0.3 ms, residual through RAM, readback
    assert gate.pass_ms(20.0, 8, cost=1.6, host=5.0, row=0.3, read=0.2) == pytest.approx(
        20 + 12.8 + 5 + 2.1 + 0.2 + gate.residual_ms(8))
    assert gate.residual_ms(8) == pytest.approx(0.63, abs=0.01)


# C1
@pytest.mark.parametrize("slow", [0.3, 1.0, 3.0, 10.0])
def test_a_slower_one_row_pass_never_makes_it_faster(slow):
    a = gate.predict({**FAST, 1: 18.6}, READ)
    b = gate.predict({**FAST, 1: 18.6 + slow}, READ)
    for k in KS:
        for case in gate.HOST:
            for s in ("chat", "edit", "repeat"):
                assert all(y <= x for x, y in zip(a[k][case][s], b[k][case][s]))


@pytest.mark.parametrize("m1,m8", [(20.5, 24), (20.8, 24), (21.5, 24), (25, 30)])
def test_the_reviews_examples_are_not_go(m1, m8):
    assert not gate.verdict(gate.predict({1: m1, 8: m8}, READ)).startswith("GO")


@pytest.mark.parametrize("over,refused", [(-1.5, False), (-0.1, False), (0.1, True), (min(gate.ROW_COST), True), (5.0, True)])
def test_no_verdict_when_the_one_row_pass_is_near_todays_whole_decode(over, refused):
    assert bool(gate.refusal({1: SLOWEST + over})) == refused


def test_the_refusal_limit_follows_the_measured_decode(monkeypatch):
    monkeypatch.setattr(gate, "BASE_NPU_MS", 20.0)
    assert not gate.refusal({1: 20.0 - min(gate.ROW_COST) - 0.1})
    assert gate.refusal({1: 20.0 - min(gate.ROW_COST) + 0.1})


def test_go_needs_room_above_the_independent_row_cost():
    limit = gate.matrices_limit(8, "edit", READ[8])
    assert gate.room_ms(limit, 8, "edit", READ[8]) == pytest.approx(gate.ROW_COST[1])
    assert gate.verdict(gate.predict({8: limit - 0.01}, READ)).startswith("GO")
    assert gate.verdict(gate.predict({8: limit + 0.01}, READ)).startswith("NO-GO")


# I1
def test_drafter_uses_the_final_hidden_state_only():
    assert (gate.DRAFT[8]["edit"][0][1], gate.DRAFT[8]["edit"][1]) == (3.66, 6.1)
    assert (gate.DRAFT[4]["edit"][0][1], gate.DRAFT[4]["edit"][1]) == (2.88, 4.8)


# I2, I4
def speeds(improved, today):
    """(low, mid, high) of the slower of edit and repeat; the other set is far above"""
    return {c: dict(edit=v, repeat=(200, 200, 200)) for c, v in dict(improved=improved, today=today).items()}


LOW, SPLIT, EDGE, HIGH = (40, 50, 60), (60, 85, 99), (60, 75, 90), (81, 90, 99)


@pytest.mark.parametrize("improved,today,start,uncertain", [
    (LOW, LOW, "NO-GO", False), (EDGE, LOW, "NO-GO", True), (SPLIT, LOW, "GO only with the improved host work", True),
    (HIGH, LOW, "GO only with the improved host work", False), (HIGH, HIGH, "GO:", False), (HIGH, SPLIT, "GO:", True)])
def test_verdict(improved, today, start, uncertain):
    text = gate.verdict({8: speeds(improved, today)})
    assert text.startswith(start) and ("not certain" in text) == uncertain


def test_one_pass_size_must_reach_both_sets():
    p = {c: dict(edit=(90,) * 3, repeat=(70,) * 3) for c in gate.HOST}
    q = {c: dict(edit=(70,) * 3, repeat=(90,) * 3) for c in gate.HOST}
    assert gate.verdict({4: p, 8: q}).startswith("NO-GO")


def test_a_go_names_what_does_not_exist_yet():
    text = gate.verdict({8: speeds(HIGH, HIGH)})
    assert "int4" in text and "hidden state" in text and "attention" in text
    assert "native" in gate.verdict({8: speeds(HIGH, LOW)})


def test_range_is_ordered():
    for case in gate.predict(FAST, READ).values():
        for sets in case.values():
            assert all(lo <= mid <= hi for lo, mid, hi in sets.values())


# I5
def test_missing_files_give_no_verdict(tmp_path, capsys):
    write(tmp_path, {k: FAST[k] for k in (1, 2, 4)})
    assert gate.main(tmp_path) == 2
    out = capsys.readouterr().out
    assert "probe-krow-full-k8.json is missing" in out and "NO VERDICT" in out and "GO only" not in out


@pytest.mark.parametrize("change", [
    dict(data_check="failed"), dict(npu_power_mode="Turbo"), dict(source="old"), dict(part="layer"), dict(k=4),
    dict(weight_mb=31.4), dict(repeats=3), dict(row_hashes=["x"] * 8), dict(row_hashes=["row0"]),
    dict(written="2026-12-27T13:00:00"), dict(written="soon"), dict(median_ms=None), dict(median_ms=float("nan")),
    dict(host_read_ms=None)])
def test_bad_result_files_give_no_verdict(tmp_path, capsys, change):
    write(tmp_path, FAST, {8: change})
    assert gate.main(tmp_path) == 2
    assert "NO VERDICT" in capsys.readouterr().out


def test_a_file_of_an_older_probe_or_a_broken_one(tmp_path, capsys):
    write(tmp_path, FAST)
    old = result(8, 18.6)
    del old["source"], old["written"]
    (tmp_path / "probe-krow-full-k8.json").write_text(json.dumps(old))
    assert gate.main(tmp_path) == 2
    (tmp_path / "probe-krow-full-k8.json").write_text("{")
    assert gate.main(tmp_path) == 2


def test_good_files_give_a_verdict(tmp_path, capsys):
    write(tmp_path, FAST)
    assert gate.main(tmp_path) == 0
    assert "Verdict: GO only with the improved host work" in capsys.readouterr().out
    write(tmp_path, {1: SLOWEST - 0.1, 2: 25.0, 4: 30.0, 8: 60.0})
    assert gate.main(tmp_path) == 0
    assert "Verdict: NO-GO" in capsys.readouterr().out


def test_a_slow_one_row_pass_prints_the_table_but_no_verdict(tmp_path, capsys):
    write(tmp_path, FAST | {1: SLOWEST + 0.1})
    assert gate.main(tmp_path) == 2
    out = capsys.readouterr().out
    assert "| 8 |" in out and "NO VERDICT" in out and "Verdict:" not in out
