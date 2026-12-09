# Apex Quant web interface

This is a separate browser UI that reuses the existing Python projection engine and SQLite ticket ledger. The Streamlit dashboard remains unchanged.

## Start it

1. Open this folder in VS Code and select the same Python interpreter/environment you use to run Streamlit.
2. In the VS Code terminal, run:

   ```powershell
   python web_app.py
   ```

3. Open `http://127.0.0.1:8765`.

The web server uses only Python's standard HTTP server plus the libraries already used by the project. It reads `.env` through the existing modules. Keep this server bound to localhost; it has no login or remote-access protection.

## Test an X session

The app does not log in with your X password. Use a spare X account, sign in to X in your browser, and create `x_cookies.json` in the project folder with only its `auth_token` and `ct0` cookie values:

```json
{"auth_token":"<cookie value>","ct0":"<cookie value>"}
```

Never paste those values into chat or share the file; they grant account access. The file is ignored by Git.

Select **Test saved X session** in the web app. It reports whether a recent-post search works and how many posts it returned without displaying post text or cookie values. X sessions can expire; replace the local cookie values when that happens.

## Included in this first web interface

- Today's game slate for NBA, NFL, NHL, CBB and CFB via the existing game feed.
- Per-game player prop analysis via the existing projection/simulation engine.
- A Player Ladder page: pick one game, one player and market, and see every alternate rung with model hit rate, implied probability, edge, last-10 record and recent form, with add-to-slip on each rung.
- A browser bet slip that can save a paper/placed ticket to the existing SQLite tracker.
- A Performance view that refreshes live score and player-stat progress every 30 seconds while open, automatically saves fully graded tickets, removes finished tickets from live tracking, and preserves outcomes in settled history. Automatic settlement leaves actual sportsbook payout blank.
- Manual per-leg settlement when a public score/stat feed cannot grade a pick.

The web UI now covers the same pages as the Streamlit dashboard (Research, Props & Parlays, Player Ladder, Top Plays, Matchups, Game Scripts, Player Explorer, NFL Data Lab, Performance, Bet Slip). Two behaviour differences remain: the parlay builder shares the Find Props odds range instead of having its own sliders, and it does not hide Questionable players automatically the way the Streamlit tab does.

## Probability and validation notes

- For two-sided moneyline, spread, and main player-prop markets, the engine normalizes both prices to remove the sportsbook overround, then blends 45% model probability with 55% no-vig market probability. This is a provisional weighting, not a historically calibrated one.
- Push-capable lines are evaluated conditionally on a non-push outcome, matching how American odds are interpreted.
- Single-sided alternate-prop quotes cannot be de-vigged without the matching opposite-side price, so they remain model/history estimates.
- Repeated simulations use stable CRC32 seeds for the same inputs.
- The grader reports Brier score, log loss, and confidence bins for settled, recorded game picks (moneyline, spread, and totals). Small bins are noisy; these scores are not a walk-forward historical backtest. The project does not currently save the dated pregame inputs and odds snapshots required to replay past seasons without data leakage, and prop outcomes are not graded in that history.
