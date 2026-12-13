# PolicyIK pose pools

The pose pools the PolicyIK lab reads ship here. The lab pins each file's FNV-1a 64 hash (the starts' in the lab file,
the others' in `reach_fr3_2f85.goal_banks.json`) and refuses any other file:

| File | Rows | FNV-1a 64 |
| :---- | :---- | :---- |
| `reach_fr3_2f85_above_table_v1_starts.pose_pool` | 150,000 train starts (joints) | `9390a4bd45dd9364` |
| `reach_fr3_2f85_above_table_v1_goals.pose_pool` | 50,000 train goals (TCP poses) | `75540827fd722e8d` |
| `reach_fr3_2f85_above_table_v1_goals_joints.pose_pool` | The train goals' joints, row for row | `897718bc47aec9ff` |
| `reach_fr3_2f85_above_table_v1_eval_tasks.pose_pool` | 4,000 held-out eval tasks | `55590083a4e3ebbe` |

They hold the rows the release's runs trained and were evaluated on. `superdex_pose_pools` built them, from the
repository root:

```bash
superdex_pose_pools assets/tasks/reach/reach_fr3_2f85.superdex_lab assets/tasks/policyik/pools \
  --bank above_table --shards 16 --z-high 1.2465 --eval 4000
```

On Linux the command rebuilds the four files bit for bit. On Windows and macOS the starts and the eval tasks come out
the same, but the train goals and their joints can differ in their last digits, because those platforms' math
libraries can differ from glibc's in the last bit; the lab then refuses them, so train on the shipped files.

See `../README.md`.
