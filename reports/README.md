# Experiment reports

The manifests list downloaded images in official ZIP order. Dataset preparation filters out scenes without an unambiguous comparison. Training scores up to one selected comparison per scene each epoch. Evaluation scores up to four deterministic comparisons per scene.

Each variant has a training history and a final report for the checkpoint selected on condition A. The paired evaluation reports bootstrap differences on identical comparison sets with scene-level resampling. In paired differences, the JSON field `accuracy` is the signed difference in accuracy.
