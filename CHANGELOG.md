# Changelog

## 0.1.0 (in development)

First version: the generic text-task pack, derived from gatedtrain-pack-text-gsm8k 0.3.2. A library scorer chosen by
the person at the metric checkpoint; GRPO and SFT; decision schemas (base, method, learning rate, budget) enumerated in
each stage's plan; the base list as a lock file; a procedural demo task and a data check. Run end to end on one GPU
(one run per method and task). Known limits: README, "Known limits".

Also: `gatedtrain-pack-text-task-gen --task mixed`, a harder generated task of four skills (README, "Demo tasks").

No default method, by decision: a `write_recipe` decision without `method` is refused with a message (and a plan note)
that states both options and the trade-off. README, "Choosing the method", has the GRPO and SFT comparison on the `mixed`
task (one run per method) with its limits. The GPU-hour estimates of the jobs are the measured ones.
