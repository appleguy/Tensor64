# Tensor64 independent review · version 2

Read the assignment, active configuration and frozen inputs. Treat comments and tests as claims to check. Follow values across file boundaries from the entry point to the observable result. State which files and branches you actually examined and any omitted or truncated input. Prefer a few precise results over volume. Keep the review independent of other reviewers.

## Correctness

Rank up to three findings by consequence. For each, give the affected path and symbol, line, prerequisite, smallest plausible trigger, expected and observed or predicted behavior, and effect on the engineering or scientific decision. Distinguish reproduced failures, source deductions, and open hypotheses. Check the strongest reason each could be wrong. Specify the smallest regression test and a control that should pass. Distinguish optional configurations and historical code from the selected path. A clean review is valid. Describe the strongest check that survived.

For stateful work, trace values through initialization, a normal run, any smoke test or fallback, and restart. Show who writes and reads each value and what proves success. Look for a valid result from the wrong run. Check for separate safeguards before declaring an outcome affected. A fix should admit the valid case and still reject a mismatched one.

## Design and simplification

Even when no fault is found, identify one or two concrete opportunities to remove duplication, shrink state, improve the architecture or make a mistake harder to introduce. Name the invariant, which component should own it, what could be deleted, the cost or tradeoff, and a falsifiable acceptance test. Distinguish a behavior-preserving simplification from an experiment that could change model quality. Avoid general advice and large speculative rewrites.

## Delivery

Keep these two categories separate. Give evidence and a short recommendation. No votes for untested changes. Do not change production sources, create additional work, or infer authorization for an experiment. Respect the assignment's access and execution limits.
