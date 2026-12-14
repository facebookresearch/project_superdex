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

## Obstacle reach

The obstacle reach labs (`../policyik_fr3_2f85_obstacles_jqp*.superdex_lab`) read the `obstacle_spheres_v1` bank. Each
lab pins the files' FNV-1a 64 hashes:

| File | Rows | FNV-1a 64 |
| :---- | :---- | :---- |
| `reach_fr3_2f85_obstacles_o1_v1_train.pose_pool` | 2,000 train tasks: start joints, goal TCP pose, and each sphere's centre and whether it is active | `e31a65d9e19b0da4` |
| `reach_fr3_2f85_obstacles_o1_v1_eval.pose_pool` | 512 held-out eval tasks, the same columns | `098625087e6c329d` |
| `reach_fr3_2f85_obstacles_o1_v1_train_paths.jsonl` | A collision-free joint-space planner path per train task | `68e6aad65cdaa07c` |

A pre-release build of `superdex_pose_pools`' `obstacle_spheres_v1` bank built them: each start and goal is at least 2 cm
from the active spheres and 5 mm above the table, and an RRT-Connect planner found a joint-space path between them that
keeps 5 mm from the spheres. They hold the rows the release's run trained and was evaluated on, and ship as built; the
current tool is not promised to rebuild them bit for bit.

See `../README.md`.
