"""PLI 6.0.3: checkpoints of a chat request's system block (end, -2048, -512 or the end of the tools block)."""
from pli.server.app import _prefix_points


def test_without_tools_usual_checkpoints():
    assert _prefix_points(8005, 0) == (5957, 7493, 8005)


def test_end_of_tools_replaces_the_minus_512_point():
    assert _prefix_points(8005, 4380) == (4380, 5957, 8005)


def test_tools_too_close_to_the_end():
    assert _prefix_points(8005, 7500) == (5957, 7493, 8005)      # less than 1 024 tokens of system text: unchanged


def test_tools_mixed_up_with_minus_2048():
    assert _prefix_points(8005, 6100) == (5957, 8005)            # within 512 of the -2048 point: not added twice


def test_short_block():
    assert _prefix_points(900, 0) == (900,)
    assert _prefix_points(400, 0) == ()
