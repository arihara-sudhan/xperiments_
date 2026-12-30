# Heuristic Learning
![Glory Lily and Sunflower Dataset](dataset/dataset.png)

A small experiment to explore whether AI coding agents can develop image classifiers using code and logic instead of neural networks.

Inspired by Jiayi Weng's [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/).

## Dataset

The `dataset/` folder contains 64 × 64 pixel-art PNG images of two flower classes:

- Glory lily
- Sunflower

## Approach

Codex observes the training images, discovers visual patterns, writes classification rules, evaluates its performance, and iteratively improves the code.

The classifier uses:

- Pure Python and programmatic logic.
- No neural networks or pretrained models.
- No external machine learning or computer vision libraries.
- No LLM calls during classification.

## Results

| Dataset | Accuracy |
|---|---:|
| Training set | 100% |
| In-distribution test set | 100% (10/10) |
| Out-of-distribution test set | 60% (6/10) |

The classifier performed well on unseen images that were similar to the training data but struggled when the image distribution changed significantly.

## Conclusion

This experiment demonstrates that a coding agent can develop effective classification rules without training a neural network.

However, generalization remains a challenge. The small synthetic dataset makes this a proof of concept rather than a production-ready classifier.

The next step is to explore continual heuristic learning by introducing more diverse training images and iteratively improving the classification logic.

## Iteration Log

| Iteration | Hypothesis and change | Validation | Decision |
|---|---|---:|---|
| 1. Green structure | Use green stem/leaf pixel count to identify glory lilies. | 19/20 (95%) | Rejected: one sunflower had similar leaf structure. |
| 2. Warm-gold mass | Count bright yellow/gold petal pixels. | 20/20 (100%) | Accepted, then improved for robustness. |
| 3. Normalized gold density | Divide warm-gold pixels by chromatic pixels to reduce crop/background sensitivity. | 20/20 (100%) | Frozen as the final classifier. |

The final rule classifies an image as a sunflower when warm-gold density is at least 0.30; otherwise it classifies it as a glory lily. It uses a dependency-free Python PNG decoder and contains no image-specific exceptions.

The classifier reached 100% on the in-distribution test set but only 60% on the out-of-distribution test set, showing that its color-based heuristic has limited generalization. Detailed hypotheses, failure analysis, regressions, and lessons learned are recorded in `EXPERIMENT_LOG.md`.
