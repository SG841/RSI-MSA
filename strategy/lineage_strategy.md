Read the actual PARENT RECIPE first. It is the only active program. A rejected change, a repair attempt and an invalid program are experiments, not properties of the parent. Check that each symbol you describe exists. Distinguish observations from guesses in the hypothesis.

Choose one measurable edit. If no local edit has improved this parent, start with a one-value CONFIG edit. Keep the rest of the file, including the training budget and architecture, identical. Identify one likely bottleneck from validation feedback:
- Little separation between training and validation and high error on both suggest incomplete fitting. Test a change in step size or examples per optimizer step.
- High training accuracy but weaker validation suggests controlling effective capacity. Consider stochastic regularization, a hidden width or a change in update noise.
- If validation peaks very early or the per-seed spread is large, address optimization stability.

Use a meaningful difference in a single parameter. Avoid changes too small to alter predictions. Do not retry an edit that has already failed on this parent. If two attempts with the same kind of intervention fail, move to an untried factor. After an accepted change, retain it unless evidence from this parent supports reversing it. Explain why the next direction follows from this parent's actual results.

If local optimization has reached a plateau and the model needs a structural edit, prefer one shape-preserving operation. Verify branch widths against the input of the next layer. Keep automatic error repair separate from a new hypothesis. Follow the required response format exactly.
