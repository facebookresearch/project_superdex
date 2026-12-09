# Episode reader fixtures

`previous_rerun_episode.rrd` is an unmodified SuperDex episode emitted by the previous native
recorder, which linked the Rerun 0.33.1 C library. It records synthetic data only.

The generator called `BeginEpisode`, wrote the static scalar `superdex.fixture.constant` with
value `1.25` at `data/fixture`, then appended three rows to `superdex.fixture.values` at that path:
`[1.5, -2.25]`, `[]`, and `[3.75]` at frames 0–2 and simulation times 0, 0.25, and 0.50 seconds.
It committed with `CommitSync` and checked the values with the original native `EpisodeReader`.
