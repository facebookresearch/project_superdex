# PolicyIK pose pools

The pose pools the PolicyIK labs read are generated, not shipped. From the repository root:

```bash
superdex_pose_pools assets/tasks/reach/reach_fr3_2f85.superdex_lab assets/tasks/policyik/pools \
  --bank above_table --shards 16 --z-high 1.2465 --eval 4000
```

The last line it prints is a JSON object whose `files` holds each pool's FNV-1a 64 hash. The lab pins
the starts' and the eval tasks' hashes, which Linux, Windows and macOS builds reproduce bit for bit. The
train goals and their joints can differ in their last digits from one platform's math library to another's,
so the goal bank takes your build's: in `reach_fr3_2f85.goal_banks.json`, copy `files.goals` into
`above_table_v1`'s `goalsFnv1a64` and `files.goals_joints` into its `goalJointsFnv1a64`. Until then the lab
refuses the goals pool and names its hash. Results from such a bank are on local train goals: label them so.

See `../README.md`.
