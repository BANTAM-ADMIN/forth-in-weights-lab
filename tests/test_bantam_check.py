"""Bantam's rules, in every state they can reach within one turn and its closing turns, against a plain statement of them.

    MEM=8g ./run.sh python -m pytest tests/test_bantam_check.py -s      (alone: it needs QwenFX's chipformer)
Larger bounds: python -m fiw.bantam_check --limit 3
"""
from fiw import bantam_check


def test_the_forth_and_the_plain_rules_agree_everywhere_they_can_reach():
    got = bantam_check.explore(1, show=lambda *a, **k: None)
    print(got)
    assert got["states"] == 264 and got["steps_checked"] == 7638
    assert bantam_check.never_trapped(1) == {"states": 264, "most_dones_before_it_ends": 3}


def test_the_check_can_fail():
    """A rule stated wrongly is caught: let done through one refusal early."""
    real = bantam_check.Rules.act

    def wrong(self, kind, file, flag, h):
        if kind == 6 and self.build and self.edits == 0 and self.rej == 1:
            self.rej += 1
        return real(self, kind, file, flag, h)

    bantam_check.Rules.act = wrong
    try:
        bantam_check.explore(1, show=lambda *a, **k: None)
    except AssertionError as e:
        assert "the rules say" in str(e)
    else:
        raise AssertionError("a wrong rule was not noticed")
    finally:
        bantam_check.Rules.act = real
