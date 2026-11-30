# Frozen Exp 3 configuration

Written before any test question was read.

```json
{
 "A": {
  "encoder": "clip",
  "quota": false
 },
 "B": {
  "score": "belief_shift",
  "beta": 0.5,
  "C": 40
 },
 "AB": "not run (test cost; decided before launch)",
 "dev_A_mean_logp": {
  "A_siglip_union": -1.0089239221573634,
  "A_clip_union": -0.9774031372174428,
  "A_siglip_quota": -1.0035418362794641,
  "A_clip_quota": -0.9834028037197543
 },
 "dev_B_mean_logp": {
  "B_belief_shift_b0.5": -0.9462453655216632,
  "B_entropy_drop_b0.5": -1.0669062883958338,
  "B_belief_shift_b2.0": -0.9507671113891362,
  "B_entropy_drop_b2.0": -1.1130053672148195
 },
 "dev_refs_mean_logp": {
  "uniform_32": -1.0142662459415868,
  "clip_logdet_32": -1.0008447206154962
 },
 "n_dev_A": 450,
 "n_dev_B": 150,
 "frozen_at": "2026-11-30 11:13:42 UTC",
 "rule": "highest mean log p(correct) on dev; ties to the simpler setting (listed first)"
}
```
