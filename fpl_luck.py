"""How lucky was everyone in your Fantasy Premier League head-to-head league?

Keeps every manager's real gameweek scores and replays the season with thousands of random fixture lists.
"""

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

API = "https://fantasy.premierleague.com/api"
WIN, DRAW = 3, 1
LAST_WEEK = 38
MAX_MANAGERS = 50  # one page of standings
BATCH = 10_000  # seasons simulated at once, to bound memory


@dataclass
class League:
    names: list[str]
    scores: np.ndarray  # managers x gameweeks
    positions: list[int] | None = None  # the real table, 1 = top
    season_weeks: int = LAST_WEEK  # including gameweeks still to come


def fetch(path):
    # The API turns away urllib's default user agent.
    with urlopen(Request(f"{API}/{path}", headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as response:
        return json.load(response)


def load_from_api(league_id):
    try:
        page = fetch(f"leagues-h2h/{league_id}/standings/")
    except HTTPError as error:
        if error.code == 404:
            raise ValueError(f"no head-to-head league has the ID {league_id}") from error
        raise
    if page["standings"]["has_next"]:
        raise ValueError(f"the league has more than {MAX_MANAGERS} managers")
    # Leagues with an odd number of managers get an "Average" team, which has no entry. `simulate` adds its own.
    managers = [row for row in page["standings"]["results"] if row["entry"] is not None]
    with ThreadPoolExecutor(4) as pool:
        histories = list(pool.map(lambda row: fetch(f"entry/{row['entry']}/history/")["current"], managers))
    return league_from_api(managers, histories, page["league"]["start_event"])


def league_from_api(managers, histories, first_week):
    # Head-to-head matches count points after paying for extra transfers.
    weekly = [{w["event"]: w["points"] - w["event_transfers_cost"] for w in history} for history in histories]
    weeks = sorted({week for scores in weekly for week in scores if week >= first_week})
    weeks = weeks[: max(row["matches_played"] for row in managers)]  # leaves out a gameweek still being played
    if not weeks:
        raise ValueError("the league has not finished a gameweek yet")
    by_position = sorted(range(len(managers)), key=lambda i: managers[i]["rank_sort"])
    positions = [by_position.index(i) + 1 for i in range(len(managers))]
    scores = np.array([[scores.get(week, 0) for week in weeks] for scores in weekly])
    return League([row["entry_name"] for row in managers], scores, positions, LAST_WEEK - first_week + 1)


def load_from_csv(path):
    """One row per manager: name, position (may be empty), then a score for each gameweek."""
    with open(path, newline="", encoding="utf-8-sig") as file:
        header, *rows = [row for row in csv.reader(file) if row]
    if [cell.strip().lower() for cell in header[:2]] != ["name", "position"]:
        raise ValueError(f"{path}: the first two columns must be name and position")
    if any(len(row) != len(header) for row in rows):
        raise ValueError(f"{path}: every manager needs a score for every gameweek")
    try:
        scores = np.array([[float(cell) for cell in row[2:]] for row in rows])
        positions = [int(row[1]) for row in rows] if rows and all(row[1].strip() for row in rows) else None
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    return League([row[0] for row in rows], scores, positions)


def round_robin(n):
    """opponents[r, i] is who plays i in round r, when everyone meets once (n even). The circle method."""
    seats = np.arange(n)
    opponents = np.empty((n - 1, n), dtype=int)
    for r in range(n - 1):
        opponents[r, seats] = seats[::-1]
        seats = np.concatenate([seats[:1], np.roll(seats[1:], 1)])
    return opponents


def simulate(scores, seasons=100_000, seed=0, season_weeks=LAST_WEEK):
    """Returns P[i, k], the chance that manager i finishes in position k (0 = top) with random fixtures.

    Fixtures follow the real game: everyone meets everyone once, that block of weeks repeats for as long as it fits in
    the season, and the weeks left over get a new order. Ties on league points go to whoever scored more in total.
    With an odd number of managers, one a week plays the league average.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2 or len(scores) < 2 or not scores.shape[1]:
        raise ValueError("need at least two managers and one gameweek")
    rng = np.random.default_rng(seed)
    managers, weeks = scores.shape
    field = np.vstack([scores, scores.mean(0)]) if managers % 2 else scores
    opponents = round_robin(len(field))
    leftover = season_weeks - season_weeks % len(opponents)
    # Less than one league point, so it only separates ties. The random part splits exact ties evenly.
    season_total = scores.sum(1)
    tie_break = 0.5 * (season_total - season_total.min()) / max(np.ptp(season_total), 1)
    counts = np.zeros((managers, managers), dtype=int)
    for start in range(0, seasons, BATCH):
        size = min(BATCH, seasons - start)
        season = np.arange(size)[:, None]
        table = np.zeros((size, len(field)))
        for week in range(weeks):
            match_round = week % len(opponents)
            if week in (0, leftover):
                order = rng.permuted(np.tile(np.arange(len(field)), (size, 1)), axis=1)
            ours = field[order, week]
            theirs = ours[:, opponents[match_round]]
            table[season, order] += WIN * (ours > theirs) + DRAW * (ours == theirs)
        ranking = np.argsort(-(table[:, :managers] + tie_break + rng.random((size, managers)) * 1e-6), axis=1)
        for position in range(managers):
            counts[:, position] += np.bincount(ranking[:, position], minlength=managers)
    return counts / seasons


def expected_positions(chances):
    return chances @ np.arange(1, len(chances) + 1)


def report(league, chances):
    expected = expected_positions(chances)
    width = max(map(len, [*league.names, "Manager"]))
    lines = [f"{'Manager':{width}}  Expected" + ("  Actual   Luck" if league.positions else "") + "  Title chance"]
    for i in np.argsort(expected):
        real = f"  {league.positions[i]:6d}  {expected[i] - league.positions[i]:+5.1f}" if league.positions else ""
        lines.append(f"{league.names[i]:{width}}  {expected[i]:8.1f}{real}  {chances[i, 0]:12.1%}")
    if league.positions:
        lines.append("\nLuck: places gained (+) or lost (-) because of the fixture list.")
    return "\n".join(lines)


def plot(league, chances, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(league.names)
    order = np.argsort(expected_positions(chances))
    fig, ax = plt.subplots(figsize=(2.5 + 0.62 * n, 1.8 + 0.42 * n), layout="constrained")
    ax.pcolormesh(chances[order], cmap="Blues", vmin=0, edgecolors="white", linewidth=1.5)
    for row, i in enumerate(order):
        for position, chance in enumerate(chances[i]):
            if chance >= 0.005:
                colour = "white" if chance > 0.55 * chances.max() else "#333333"
                ax.text(position + 0.5, row + 0.5, f"{chance:.0%}", ha="center", va="center", fontsize=8, color=colour)
        if league.positions:
            ax.add_patch(plt.Rectangle((league.positions[i] - 1, row), 1, 1, fill=False, edgecolor="#d9480f", lw=2.5))
    ax.set_xticks(np.arange(n) + 0.5, range(1, n + 1))
    ax.set_yticks(np.arange(n) + 0.5, [league.names[i].replace("$", r"\$") for i in order])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.invert_yaxis()
    ax.set_xlabel("Finishing position")
    ax.set_title("Chance of each finish with random fixtures", loc="left", fontsize=12)
    if league.positions:
        ax.set_title("orange box: where they really finished", loc="right", fontsize=9, color="#d9480f")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="fpl-luck", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("league", help="ID of a head-to-head league, or a CSV file of scores")
    parser.add_argument("--seasons", type=int, default=100_000, help="random fixture lists to try (default 100,000)")
    parser.add_argument("--plot", type=Path, metavar="FILE", help="also save a chart, e.g. luck.png")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.seasons < 1:
        parser.error("--seasons must be at least 1")
    try:
        league = load_from_api(int(args.league)) if args.league.isdigit() else load_from_csv(args.league)
        chances = simulate(league.scores, args.seasons, args.seed, league.season_weeks)
    except (ValueError, OSError, URLError) as error:
        sys.exit(f"fpl-luck: {error}")
    print(report(league, chances))
    if args.plot:
        plot(league, chances, args.plot)


if __name__ == "__main__":
    main()
