from pathlib import Path

import numpy as np
import pytest

import fpl_luck
from fpl_luck import League, league_from_api, load_from_csv, main, round_robin, simulate

EXAMPLE = Path(__file__).parents[1] / "examples" / "league.csv"


@pytest.mark.parametrize("n", [2, 4, 12, 20])
def test_everyone_meets_everyone_once(n):
    opponents = round_robin(n)
    everyone = np.arange(n)
    for opponent in opponents:
        assert (opponent[opponent] == everyone).all() and (opponent != everyone).all()
    for i in range(n):
        assert set(opponents[:, i]) == set(range(n)) - {i}


def test_the_best_score_every_week_always_wins():
    chances = simulate([[90] * 9, [50] * 9, [40] * 9, [30] * 9], seasons=200)
    assert (chances == np.eye(4)).all()


def test_equal_managers_have_equal_chances():
    assert simulate(np.full((4, 6), 50), seasons=40_000) == pytest.approx(np.full((4, 4), 0.25), abs=0.015)


def test_a_league_small_enough_to_work_out_by_hand():
    # One week, scores 4 > 3 > 2 > 1, three equally likely fixture lists. The top scorer always wins. Third beats
    # fourth only when they meet (1 in 3), and then second lost to the top scorer, so third finishes second.
    chances = simulate([[4], [3], [2], [1]], seasons=60_000)
    assert chances[0, 0] == 1
    assert chances[2] == pytest.approx([0, 1 / 3, 2 / 3, 0], abs=0.01)
    assert chances[1] == pytest.approx([0, 2 / 3, 1 / 3, 0], abs=0.01)


def test_fixtures_repeat_except_in_the_leftover_weeks():
    # As above, but the first round is played twice and everyone draws in the other weeks. Third now passes second only
    # if the top scorer meets second both times: 1 in 3 when the fixtures repeat, 1 in 9 when they are drawn again.
    scores = np.full((4, 6), 50)
    scores[:, [0, 3]] = [[4], [3], [2], [1]]
    assert simulate(scores, seasons=60_000, season_weeks=6)[2, 1] == pytest.approx(1 / 3, abs=0.01)
    assert simulate(scores, seasons=60_000, season_weeks=5)[2, 1] == pytest.approx(1 / 9, abs=0.01)


def test_odd_leagues_play_the_average_and_chances_add_up():
    chances = simulate(np.random.default_rng(1).integers(20, 90, (5, 38)), seasons=500)
    assert chances.shape == (5, 5)
    assert chances.sum(0) == pytest.approx(np.ones(5)) and chances.sum(1) == pytest.approx(np.ones(5))


def test_api_scores_pay_for_transfers_and_start_with_the_league():
    managers = [
        dict(entry_name="B", rank_sort=2, matches_played=2),
        dict(entry_name="A", rank_sort=1, matches_played=2),
    ]
    week = lambda event, points, cost=0: dict(event=event, points=points, event_transfers_cost=cost)  # noqa: E731
    league = league_from_api(
        managers, [[week(1, 99), week(2, 60, 8), week(3, 40), week(4, 9)], [week(3, 70)]], first_week=2
    )
    assert league.names == ["B", "A"] and league.positions == [2, 1]
    assert league.scores.tolist() == [[52, 40], [0, 70]]  # week 1 is before the league, week 4 is unfinished
    assert league.season_weeks == 37


def test_example_runs_and_draws_a_chart(tmp_path, capsys):
    main([str(EXAMPLE), "--seasons", "500", "--plot", str(tmp_path / "luck.png")])
    assert "Title chance" in capsys.readouterr().out
    assert (tmp_path / "luck.png").stat().st_size > 10_000
    assert len(load_from_csv(EXAMPLE).names) == 10


@pytest.mark.parametrize(
    "text", ["who,1\nA,3\n", "name,position,1\nA,1\n", "name,position,1\nA,1,x\n", "name,position,1\nA,1,5\n"]
)
def test_bad_files_end_with_a_message(tmp_path, text):
    path = tmp_path / "bad.csv"
    path.write_text(text)
    with pytest.raises(SystemExit, match="fpl-luck: "):
        main([str(path)])


def test_an_unknown_league_ends_with_a_message(monkeypatch):
    def missing(path):
        raise fpl_luck.HTTPError(path, 404, "Not Found", {}, None)

    monkeypatch.setattr(fpl_luck, "fetch", missing)
    with pytest.raises(SystemExit, match="no head-to-head league"):
        main(["1"])


def test_report_without_a_real_table():
    text = fpl_luck.report(League(["A", "B"], np.ones((2, 1))), np.eye(2))
    assert "Luck" not in text and "A" in text
