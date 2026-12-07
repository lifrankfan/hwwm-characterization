# Separate historical Reach-v3 quality context

The [recovered evaluation](closed-loop-eval-recovered.json) contains two completed
trials from a three-trial, 180-second timed-out development evaluation. It used
**N=16, I=2, five future controls**, growing history (up to three frames), and
executed the first action. Seed 10000 failed after 100 actions; seed 10001
succeeded after 93. The missing third episode is not a failure or success.

The [CPU action replay](action-replay-validation.json) verifies the recorded
trajectory, not another neural-policy trial. The successful replay reached
0.049797 m, under the 0.05 m benchmark threshold; maximum proprioception replay
error was 1.68e-8. Goal-hand distance in the evaluation JSON is a different
quantity from benchmark target distance; do not substitute one for the other.

This is **not a reliable success-rate estimate**, not the official MT1 protocol,
and not quality evidence for the N=300/I=10 characterization or any optimization.
The record identifies a checkpoint path but does not establish a matched-weight,
matched-config, paired-seed quality comparison with the characterization. Do not
pool historical timings, stage percentages or energy into the current study.

See [capture-details.json](capture-details.json) for source and packaged hashes. No new
simulation, neural inference or GPU work was performed for this audit.
