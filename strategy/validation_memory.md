## PRIOR VALIDATION EVIDENCE
These independent search histories started at the same baseline. They are evidence, not
inherited changes. Shown: the best non-duplicate root edit in each history, rescored on
12 training seeds. dS is validation gain; weak net is corrections minus new errors.
These are selected results, so gains can be optimistic. No held-out results were used.

more_s0 #16: dropout=0.4 | dS +0.795, weak net +1, checks: pass
robust_s1 #5: LateFusion, LateFusionResidual, ResidualFusion, SubNet, build_model, build_optimizer, compute_loss, masked_mean | dS +0.370, weak net +4, checks: gain
more_s1 #24: lr=0.0005 | dS +0.270, weak net -6, checks: gain|weak
robust_s0 #13: LateFusion | dS +0.217, weak net +5, checks: gain|mae
robust_s2 #28: LateFusion | dS +0.212, weak net -5, checks: gain|weak
more_s2 #5: LateFusion, ResidualFusionHead | dS +0.162, weak net +3, checks: gain

## TRANSFER POLICY
Check the actual parent against these records before editing. Give priority to a simple
single-factor change with positive gain, no weak regression and passing checks. Verify
the hypothesis under the larger seed budget before combining it with any other edit.
If the same change has already been tried here, propose an untried neighboring value
or a distinct single-variable change. Keep a good inherited setting intact unless the
current diagnostics give evidence to reverse it. A configuration-only hypothesis should
modify just one used configuration literal. Copy the rest of the parent exactly. Name
the evidence behind your choice and predict the effect on weak polarity and MAE.

Repeated invalid or identical outputs are not progress. If recent edits do not affect
predictions, check the active forward path and early stopping. Do not spend the window
on repeated changes to inactive code. Treat all historical suggestions as fallible.
