# F1 Fantasy 2027 engine

Simulates every race weekend of the 2027 season, works out which transfers and chips are worth making in F1 Fantasy, and keeps track of your team from week to week. It runs on your own computer.

It comes with a **synthetic** 2027 season, so everything works before you add any data. The calendar and line-up are real; the prices, pace figures and past scores are invented. Don't pick a team from them.

## Setup

You need Python 3.11 or newer. Run everything from this folder.

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

On Windows, use `.venv\Scripts\activate` instead.

```bash
pip install -e ".[dev]"
```

Try the whole pipeline on the synthetic season. It takes about a minute and saves nothing.

```bash
python -m engine.cli demo
```

Open the dashboard at http://localhost:8501:

```bash
streamlit run dashboard/app.py
```

Run the tests:

```bash
pytest
```

## Each week

1. **Prices and results.** Load this round's price list, the last round's scores and the last race's results (see [Real data](#real-data)). The results teach the engine who is quick.
2. **This weekend.** Enter grid penalties, rain and safety car chances, and FP2/FP3 pace, by hand or fetched from OpenF1.
3. **Season and chips.** Plan the season to see where each remaining chip is worth most. Redo it every few weeks.
4. **Transfers.** Compare holding with 1, 2, 3 or more transfers. Each row shows the change in expected points (xP) after the hit, the effect on your budget, and how often it beats holding. If a plan needs a hit, the page says whether it is worth taking.
5. **Final Fix, if you play it.** Choose the chip under Commit once qualifying is over. Fetch the grid or type it in, and the page compares every swap you can afford with keeping the chip for later.
6. **Commit.** After you make the moves in the game, commit them here. That saves the new line-up, purchase prices, bank, free transfers and chips, and moves on to the next round. You can undo it on the History page.

Before the first race, choose **Pick my first team** and the optimizer spends the $100M for you.

The same results are available in a terminal: `python -m engine.cli xp`, `recommend`, `chips` or `final-fix --boost VER`.

## Real data

Start a `data/season` folder. It begins as a copy of the synthetic files, is ignored by git, and is used instead of them from then on.

```bash
python -m data.ingest init
```

| What | How |
|---|---|
| Prices and scores | `python -m data.ingest prices --round 5` reads the official game's feed, or `import-prices my.csv`, or upload on the My team page |
| Results so far | `python -m data.ingest results` gets every finished race from OpenF1. Run it after each one. The first run takes about 20 seconds a race |
| Pre-season test pace | `python -m data.ingest import-testing my.csv` |
| Practice pace | `python -m data.ingest practice --location Suzuka --session "Practice 2"`, or the Fetch button on This weekend |
| Calendar check | `python -m data.ingest schedule` compares `calendar.csv` with FastF1 |
| Starting pace, reliability, pit crews | Edit `drivers.csv` and `constructors.csv` before the season. Results then move them round by round |
| Mid-season driver changes | Edit `drivers.csv`. `prices` tells you when the game has moved someone |

CSV columns:

- **Prices:** `round, asset_id, price`, and `points` once the round has been run. `price` is what applies *to* that round. An optional `team` keeps a driver's scores from an old team out of their new price.
- **Testing:** `driver_id, session, laps, reference_lap_s, short_run_gap_s, long_run_gap_s`. Gaps are in seconds to the quickest car; the last two can be blank.

Every import is checked first. An error names the column and line, and your old file stays as it was. The full schemas are in `data/schemas.py`.

Notes on the sources:

- **OpenF1** is free for finished sessions and limited to about 30 requests a minute. Everything is cached as parquet in `data/cache`.
- **FastF1** gives schedules and results without an account. Since version 3.10 it needs an F1 login for lap times (`F1_USERNAME` and `F1_PASSWORD` in your environment). Without one, practice pace comes from OpenF1.
- **The official feed** is undocumented and could change without notice. `python -m data.ingest check-feed --round 5` says whether it has. A feed that no longer looks right is refused, and the CSV import still works.

## How it works

```
data/        FastF1, OpenF1 and official-feed clients, parquet cache, CSV schemas, mock season
engine/      rules, scoring, price changes, transfer rules, pipeline, command line
modeling/    pace, reliability and pit crews, learned from results
simulator/   Monte Carlo race weekend
optimizer/   transfer model, season chip plan, recommendations
backtest/    replays finished seasons without looking ahead
state/       your team, in SQLite
dashboard/   Streamlit pages
scripts/     mock data generator, scoring backtest, simulator calibration
config/      rule changes, without touching code
```

**Simulator.** Each of 10,000 weekends draws form for every car and driver, runs Q1 to Q3, applies grid penalties, runs the race (and Sprint) with weather, safety cars, retirements and overtakes, draws every pit stop, and scores the result. For each driver and constructor you get xP, variance, the 10th percentile, the average of the worst 10% of weekends, and the chance of scoring below zero. Shorter 290 km races mean slightly fewer retirements.

**Learning from results.** Each race gives two numbers per driver: the gap to the quickest car in qualifying and in race pace. Both allow for the conditions everyone shared, such as a drying track or a safety car. A Kalman filter turns them into a rating for every car and every driver, moving each one by as much as the evidence deserves. Team-mates and drivers who change teams are what tell car and driver apart. Retirements and pit stops update the same way, more cautiously because there are few of them. A forecast for a round only ever uses the rounds before it.

**Transfers.** A mixed-integer program (SciPy's HiGHS solver) plans the next few rounds together. It tracks who you hold, cash at expected future prices, free transfers including the carried one, hits, the 2x Boost and chips. It is solved once per number of transfers, so each row is the best plan for that count.

**Budget against points.** Each extra $M at the end of the plan is valued at what it should buy in the races after it: the engine measures how much better the best team gets with a bigger budget. The *Weight on budget growth* slider scales that, and 0 plays for points alone.

**Is a -10 worth it?** The best plan with a hit is compared with the best plan without one, on points and budget together. You also see the round by which it has paid for itself and how often it comes out ahead.

**Final Fix.** The race is simulated again from the real grid, and qualifying pace carries over into it. The best swap is then weighed against keeping the chip: in each later round you will also see the grid before deciding, so waiting is worth more than any one round's average. Look out for quick cars that start near the back. Places gained score points, and in 2026 the quick cars that started 17th or lower averaged 44 race points, against 18 for those in the top five. That is only nine cases.

**Chips.** Every chip is valued in every remaining round, then rounds are assigned so that the total is highest with one chip per round. The season is replayed with the chips in place to get the final figure.

## The rules used

F1 had not published the 2027 F1 Fantasy rulebook when this was written (December 2026), so scoring follows the [official 2026 rules](https://fantasy.formula1.com/en/game-rules). When the new ones appear, put any differences in `config/rules_override.yaml`. The game now calls the DRS Boost the "2x Boost".

| | Points |
|---|---|
| Qualifying | 10 to 1 for P1 to P10; no time or disqualified -5 |
| Constructor in qualifying | neither car in Q2 -1, one 1, both 3; one in Q3 5, both 10 |
| Sprint | 8 to 1 for P1 to P8; fastest lap 5; not classified -10; at most -10 for places lost |
| Race | 25, 18, 15, 12, 10, 8, 6, 4, 2, 1; fastest lap 10; Driver of the Day 10 (drivers only); not classified -20 |
| Sprint and race | ±1 per place against the starting grid; +1 per overtake |
| Fastest pit stop | under 2.00s 20, under 2.20s 10, under 2.50s 5, under 3.00s 2; quickest of all +5; world record +15 |
| Transfers | 2 free, 1 unused one carries over; each extra -10 |

Where the rules leave room for doubt:

- **Constructor race disqualification.** The rules table says -20 per driver; a footnote says -30. The engine uses -30.
- **Wildcard and carried transfers.** The rules don't say whether a transfer carries over after a Wildcard. The engine assumes not.
- **Price changes.** F1 doesn't publish the formula. See the next section.

## How it was checked

- **Scoring against the official 2026 scores**, rebuilt from OpenF1 results over 23 rounds:

  | Session | Matches |
  |---|---|
  | Qualifying | 493 of 493 |
  | Q2/Q3 bonus | 240 of 240 |
  | Sprint | 131 of 131 |
  | Race | 495 of 498 |

  The three race misses are all from Monaco, probably a change to the results after the race. F1 doesn't publish validated overtakes, fastest lap or Driver of the Day per race, so for Sprints and races the check is that what's left after everything else is a whole number of zero or more. Repeat it with `python -m scripts.backtest_scoring --rounds 1-5`.
- **How the price model was checked.** The change depends on average points over the last three rounds per $M of price. That rule was worked out from the official 2026 feed and matches 717 of 720 price changes for assets on sale in both rounds. When a driver changes teams, the game sells them as a new asset with its own price, and rounds they sat out don't count towards the average.
- **Forecasts against 2026.** With settings tuned on 2025 only, and each round forecast from the rounds before it, expected points ranked the drivers (rank correlation 0.62) about as well as their prices did (0.62), and better than their average so far (0.60) or their last three scores (0.55). For constructors it was 0.79 against 0.74 to 0.75. The range meant to hold 80% of scores held 85%.
- **Optimizer against brute force.** On small random problems, the tests list every possible sequence of teams and chips and compare the best with the solver's answer.
- **Simulator against 2026.** Places gained and lost, retirements and overtakes are close to the real season. Repeat it with `python -m scripts.calibrate`.

## Would it have worked in 2026?

`backtest` replays the season one deadline at a time. Before each round, the engine sees only what was known then: earlier results and scores, and that round's prices. Its picks are then scored with the official points. Starting pace came from the opening prices.

Points a round, over the whole season and averaged over seven 10-round runs that each began with a fresh team:

| Strategy | Whole season | 10-round runs |
|---|---|---|
| Engine, with chips | 250 | not run |
| Engine | 241 | 223 |
| Engine, points only (no value on budget) | 229 | 223 |
| Engine, one race ahead | 230 | 221 |
| Expect everyone's last three scores again | 238 | 207 |
| Pick once and hold | 188 | 207 |
| Average player, before hits and chips | 166 | |

- The engine beat the average player in 22 of 23 rounds. That average includes teams nobody looks after.
- It beat going by recent scores in 5 of the 7 shorter runs, but only by 3 points a round over the whole season, which is within luck. That rule still uses this optimizer and its prices.
- Planning several races ahead and valuing budget made no clear difference in the shorter runs. The gain over the whole season may be luck.
- It almost never found a hit worth taking.
- Chips added 209 points over the season.

This is one season, and the shorter runs overlap, so it is one sample seen from several sides. The next section tries three more. The simulator's constants and the price formula were also worked out from 2026, which flatters every strategy here. To repeat it:

```bash
python -m data.history --season 2026
```

```bash
python -m backtest.replay --season 2026 --chips
```

Add `--windows` for the shorter runs. The first command needs the game's feed to be serving 2026 still.

## Does it hold up in other seasons?

2026 helped shape this engine, so `backtest.seasons` also plays 2023, 2024 and 2025. The results are real. **The prices are not**: nobody seems to have kept the official ones, so each season opens on 2026's price ladder, ordered by the season before, and then moves by the engine's price formula. All of it is scored under 2026's rules, without pit stops and Driver of the Day, which weren't recorded.

Points a round over the whole season, without chips, averaged over 10 runs with different random draws:

| Strategy | 2023 | 2024 | 2025 | 2026, official prices |
|---|---|---|---|---|
| Engine | 252 | 234 | 205 | 238 |
| Engine, points only | 252 | 229 | 204 | 236 |
| Engine, one race ahead | 253 | 224 | 202 | 229 |
| Expect everyone's last three scores again | 246 | 211 | 196 | 238 |
| Pick once and hold | 140 | 151 | 206 | 195 |

The engine's lead in points a round, with a 95% range that allows for luck from round to round:

| Against | 2023 to 2025 | With 2026 |
|---|---|---|
| Last three scores | +12 (+1 to +23) | +9 (-1 to +20) |
| Engine, one race ahead | +4 (-1 to +8) | +5 (0 to +10) |
| Engine, points only | +2 (-2 to +5) | +2 (-3 to +6) |

- **Against recent scores it is probably better, not certainly.** It led in 2023, 2024 and 2025 and drew level in 2026. The range only just clears zero, and doesn't with 2026 included.
- **Planning ahead and valuing budget have not been shown to help.** They lean the right way and don't appear to hurt, so they stay on by default.
- **"Pick once and hold" is close to a lottery.** It is one decision a season, so it gets no range. In 2023, the two runs in ten that began with Verstappen averaged 191 and 202 a round, and the others 120 to 138.
- **The forecasts are modest.** From round 4 on, expected points ranked the drivers better than their last three scores did in all four seasons (rank correlation 0.49 to 0.63, against 0.42 to 0.57), and about as well as price did in three of them. The range meant to hold 80% of scores held 84% to 92%, so it is a little too wide.

**Can it see the future?** Before any run, everything from a round onwards is replaced with nonsense, and the advice for that round has to come out identical. It did in all 20 rounds tried, five a season, among them first and last races, Sprints and changes of driver. One small peek remains for every strategy: races that were later cancelled are missing from the calendar from the start.

**What this can't tell you.** Four seasons is a small sample, and the ranges cover luck within them, not how different 2027 may be. Rating settings were tuned on earlier seasons only, except that 2023 has none before it and uses 2024 and 2025. The simulator's constants come from 2026, and 2025 was used while the engine was being built.

To repeat it (the downloads take about 15 minutes a season, the runs two to three hours):

```bash
python -m backtest.past_seasons --seasons 2023 2024 2025
```

```bash
python -m backtest.seasons
```

You can stop the second command and start it again. `--check` only looks for leaks, and `--report` prints the tables from the runs that have finished.

## Limits

- The forecasts start from the pace figures you give it. It has not been shown that following its advice wins leagues.
- The season plan assumes today's pace order holds, with growing uncertainty. It can't foresee upgrades, injuries or driver swaps, so it makes few late transfers and undervalues the Wildcard, whose main use is reacting to surprises.
- The three-week windows used for the season plan are near-optimal, not proven best for the whole season.
- Reports disagree on Monaco's 2027 distance. `calendar.csv` uses 260 km for it and 290 km everywhere else.
- Tyres, fuel and traffic are not taken out of race pace. Practice pace is entered as you see it.

This is an unofficial project, not associated with Formula 1 or the official game.

## Licence

[MIT](LICENSE).
