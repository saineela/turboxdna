from ngpu.sim import accepted_per_pass, passes


def test_no_repeats_gives_one():
    assert accepted_per_pass(ref=list(range(100, 140)), prompt=list(range(20)), k=4) == 1.0


def test_repeating_output_is_mostly_accepted():
    assert accepted_per_pass(ref=[5, 6, 7, 8] * 4, prompt=[5, 6, 7, 8] * 2, k=4) >= 3.0


def test_k1_is_plain_decoding():
    assert accepted_per_pass(ref=[5, 6, 7, 8] * 4, prompt=[5, 6, 7, 8] * 2, k=1) == 1.0


def test_wrong_guesses_never_go_below_one():
    # the two-token match is always followed by a different token than last time
    ref = [t for i in range(10) for t in (1, 2, 50 + i)]
    assert accepted_per_pass(ref, prompt=[1, 2, 3], k=8) == 1.0


def test_every_token_is_counted_once():
    ref = [9, 5, 6, 7, 8, 5, 6, 7, 8, 1, 2]
    n, p = passes(ref, prompt=[5, 6, 7, 8], k=4)
    assert n == len(ref) - 1 and 1 <= p <= n


def test_empty_and_single_token_answers():
    assert accepted_per_pass([], [1, 2], 4) == 1.0
    assert accepted_per_pass([3], [1, 2], 4) == 1.0
