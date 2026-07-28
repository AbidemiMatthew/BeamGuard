# Revision-aligned BeamGuard planner

## Indexing and coverage

The implementation uses zero-based Python indices internally.  The codebook is
a finite ordered field of view.  For center `c` and odd virtual width `w`,
coverage is

```text
V(c,w) = {m in {0,...,M-1}: |m-c| <= floor((w-1)/2)}.
```

The set is clipped at `0` and `M-1`; it never wraps between the two boundaries.

## Candidate centers

For each forecast step, the center set is the ordered unique union of the top
`K_c` posterior entries and the top `K_c` auxiliary-power entries:

```text
C_t = uniq(Top_Kc(q_hat) union Top_Kc(p_hat)),  K_c = 10.
```

## Risk-aware action score

Every center is paired with every allowable width in `{1,3,5}`.  The predicted
miscoverage risk is one minus the posterior mass inside the covered set.  The
score is

```text
eta(w) * max_{m in V(c,w)} p_hat[m]
- lambda_w * (w - 1)
- lambda_rho * max(rho(c,w) - beta, 0)
- lambda_sw * 1{c != previous_center}.
```

Actions with risk no larger than `hard_risk_cap` are feasible.  The highest
score is selected.  If the feasible set is empty, the minimum-risk candidate is
selected deterministically.

## Temporal use

There is no horizon-wide dynamic program.  `plan(...)` returns a greedy
per-step diagnostic rollout for compatibility with the evaluation utilities.
In receding-horizon operation, `first_action` is applied at the current decision
time and the planner is invoked again after the next observation.

## Realized metrics

The existing `outage` key remains the threshold-based empirical outage used by
the public evaluation scripts.  `coverage_miss_rate` is also returned to expose
the distinct event that the measured best-beam index lies outside the selected
virtual coverage.
