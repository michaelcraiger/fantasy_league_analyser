# FPL luck: how lucky were you in your Fantasy Premier League head-to-head league?

In a Fantasy Premier League (FPL) head-to-head league, you can score well every week and still finish mid-table because you kept meeting whoever was having their best week. This tool measures that luck. It keeps everyone's real gameweek scores, replays the season with 100,000 random fixture lists, and compares where each manager really finished with where they finish on average.

![Heatmap of each manager's chance of finishing in each position of an FPL head-to-head league, with their real finish outlined](docs/luck.png)

*A made-up league. Ann really came 2nd, but with random fixtures she averages 5th. Jack came last and averages between 6th and 7th.*

## Install

You need Python 3.10 or newer.

```bash
pip install git+https://github.com/michaelcraiger/fantasy_league_analyser
```

## Analyse your league

```bash
fpl-luck 123456 --plot luck.png
```

Replace `123456` with your head-to-head league's ID, which is the number in the address when you open the league on the [FPL website](https://fantasy.premierleague.com). You don't need to sign in. It works part-way through a season, for leagues of up to 50 managers.

```
Manager  Expected  Actual   Luck  Title chance
Grace         2.5       1   +1.5         37.8%
```

- **Expected:** average finishing position over all the random fixture lists.
- **Luck:** places gained (+) or lost (-) because of the fixtures.
- **Title chance:** how often they finish top.

For another game, or an old season, put the scores in a CSV file like [`examples/league.csv`](examples/league.csv) and pass its name instead of a league ID.

## How it works

It's a Monte Carlo simulation of the fixture list:

- **Scores** are the real ones, after paying for extra transfers.
- **Fixtures** follow the pattern of real FPL leagues: everyone meets everyone once, that block repeats, and the weeks left over at the end of the season get a new order.
- **Points** are 3 for a win and 1 for a draw. Ties go to whoever scored more over the season.
- **Odd number of managers:** one manager a week plays the league average.

It assumes managers would have picked the same teams against any opponent.

FPL deletes gameweek details when a new season starts, so run it before then.

## Develop

```bash
pip install -e ".[dev]"
pytest
```

This project isn't affiliated with the Premier League.
