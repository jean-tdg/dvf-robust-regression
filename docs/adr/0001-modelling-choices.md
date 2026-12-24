# ADR 1: modelling choices

Date: 24 December 2026. Status: accepted.

## Context

DVF has no sale identifier. The price shown is the total of the sale, repeated on every line. The 2025 file has 3,793,113 lines.

## Decisions

1. A sale is rebuilt from its date, price, commune and disposition number. We keep ordinary sales with exactly one dwelling and no business premises.
2. No training sale is removed because of its price. Sales at €1 stay in the data, since resistance to these points is the question asked.
3. The target is the logarithm of the price.
4. Location enters through an encoding of the price per square metre by department, commune and cadastral section. Each level is shrunk towards the previous one with a weight of 10 sales. The encoding of a training row never uses its own price.
5. Validation is chronological. Models are chosen on July to October, and the test period (November and December) is used once.
6. The constants of the robust losses are those of the guide (definition 7.12). They are not tuned.
7. The selected linear regression is the one with the lowest mean error on the contaminated data of the `stress` experiment. This is the MM-estimator.

## Consequences

- Two different sales on the same day, in the same commune and at the same price are merged, then dropped if they contain two dwellings.
- A sale across two communes is split, and each part carries the total price.
- The encoding is clipped at 3 robust standard deviations, so least squares also gets partial protection.
- Boosting stops at 2,000 trees. The absolute loss reaches this limit on the last validation period, so a small gain is still possible with more trees.
