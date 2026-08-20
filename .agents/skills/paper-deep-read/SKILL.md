---
name: paper-deep-read
description: Use when deeply reading a light-field/computational-imaging paper or PDF to extract implementable details, assumptions, experiments and limitations. Do not use for broad literature discovery.
---

# Paper deep read

1. Identify the exact paper/version.
2. Extract only what the paper actually supports.
3. Produce:
   - citation metadata if available;
   - problem and motivation;
   - input/output definitions;
   - LF representation and tensor shapes;
   - architecture block-by-block;
   - formulas that affect implementation;
   - losses;
   - datasets and view-selection settings;
   - training hyperparameters;
   - metrics;
   - main quantitative results;
   - ablations;
   - real-world tests;
   - limitations/failure cases;
   - code/model availability if explicitly verified.
4. Mark missing information as "not specified".
5. Add "Implementation implications for FlatLight" as INFERENCE, not as paper fact.
6. Save structured notes to research/technical_notes/ when asked to persist them.
