# Split Protocols

All partitions are constructed at the segment level to prevent
temporally adjacent samples from one trajectory from appearing in both
training and test sets.

## Joint day--night protocol

Disjoint training, validation, calibration, and test segments are drawn
from Scenarios 32 and 33.

## Zero-shot transfer

The predictor is trained on one scenario and evaluated on another
without target-domain adaptation.

## Limited target-domain adaptation

A stated target-domain fraction is used for adaptation.

## Held-out scenarios

Training, validation, and calibration use Scenarios 32 and 33.
Scenario 31 or Scenario 34 is reserved exclusively for testing.

## Random seeds

Main multi-seed experiments use `7, 13, 23, 37, 53`.
