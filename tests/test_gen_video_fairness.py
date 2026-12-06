"""Fairness of the video against the general model (Nicolas, 25/11/2026 0 h 43)."""

from pli.gen.child_video import Fairness


def suite(e, t0, duration, general=True, voice=False, pas=1.0):
    """Runs the watcher every second; returns the seconds worked while the general flag was up, and pauses."""
    t, paused, work, pauses = t0, False, 0.0, 0
    while t < t0 + duration:
        wanted = e.pause_wanted(general, voice, paused, t)
        if wanted and not paused:
            paused, pauses = True, pauses + 1
            e.pause_started(voice)
        elif not wanted and paused:
            paused = False
        if not paused:
            work += pas
        t += pas
    e.pause_wanted(False, False, paused, t)                 # the general model is idle again
    return work, pauses


def test_yields_at_once_until_it_has_points_then_works_through_slices_twice_as_long():
    e = Fairness(points=3, slice_s=30, slice_max_s=600)
    for i in range(3):                                         # three text requests: paused at once each time
        assert suite(e, i * 1000, 60) == (0.0, 1)
    assert e.points == 3
    assert suite(e, 5000, 120) == (30.0, 1)                     # 4th: works 30 s, then yields
    assert e.slice_s == 60
    assert suite(e, 6000, 120) == (60.0, 1)                     # 5th: 60 s
    assert suite(e, 7000, 300) == (120.0, 1)                    # 6th: 120 s
    assert e.view() == {"points": 6, "slice_s": 240.0, "privilege": True}


def test_a_short_text_request_inside_the_slice_never_pauses_the_video():
    e = Fairness(points=0, slice_s=30)
    assert suite(e, 0, 10) == (10.0, 0)
    assert e.slice_s == 30                                    # slice not used up: not doubled


def test_voice_always_pauses_at_once_and_gives_no_point():
    e = Fairness(points=0, slice_s=30)
    assert suite(e, 0, 20, general=False, voice=True) == (0.0, 1)
    assert e.points == 0


def test_off_pauses_at_once_every_time_and_slice_is_capped():
    e = Fairness(points=0, slice_s=30, active=False)
    assert suite(e, 0, 60) == (0.0, 1)
    e = Fairness(points=0, slice_s=400, slice_max_s=600)
    suite(e, 0, 500)
    assert e.slice_s == 600
