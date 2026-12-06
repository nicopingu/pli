"""lfm-latence: a raw prompt's shared instructions are found from the last raw prompts (families that ask for it)."""

from pli.server.prompt_blocks import PromptBlocks


class Probe(PromptBlocks):
    pass


def test_off_by_default():
    app = Probe()
    assert app.raw_prefix_len(list(range(400))) == 0
    assert app.raw_prefix_len(list(range(400)) + [9]) == 0


def test_the_prefix_shared_with_a_recent_prompt():
    app = Probe()
    app.raw_prefix_reuse = True
    system = list(range(1, 431))
    assert app.raw_prefix_len(system + [901, 902]) == 0          # nothing before it
    assert app.raw_prefix_len(system + [903, 904, 905]) == 430   # the shared block
    assert app.raw_prefix_len(system + [903, 904, 905]) == 0     # the same prompt again: nothing to keep
    assert app.raw_prefix_len(system + [906]) == 430


def test_short_matches_and_other_prompts_are_left_alone():
    app = Probe()
    app.raw_prefix_reuse = True
    app.raw_prefix_len(list(range(1, 200)) + [7])
    assert app.raw_prefix_len(list(range(1, 200)) + [8]) == 0     # under raw_prefix_min
    assert app.raw_prefix_len([5000 + i for i in range(600)]) == 0
