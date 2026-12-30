"""Stratified internal cross-validation over dataset/train only."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from heuristic_classifier import classify, image_features


TRAIN_ROOT = Path(__file__).parent / "dataset" / "train"
FOLDS = 5


def training_examples() -> list[tuple[Path, str]]:
    examples: list[tuple[Path, str]] = []
    for class_dir in sorted(TRAIN_ROOT.iterdir()):
        if not class_dir.is_dir():
            continue
        for image_path in sorted(class_dir.glob("*.png")):
            examples.append((image_path, class_dir.name))
    if len(examples) != 20:
        raise RuntimeError(f"Expected exactly 20 training images, found {len(examples)}")
    return examples


def stratified_folds(examples: list[tuple[Path, str]]) -> list[list[tuple[Path, str]]]:
    by_class: dict[str, list[tuple[Path, str]]] = {}
    for example in examples:
        by_class.setdefault(example[1], []).append(example)
    folds = [[] for _ in range(FOLDS)]
    for class_examples in by_class.values():
        for index, example in enumerate(class_examples):
            folds[index % FOLDS].append(example)
    return folds


def evaluate() -> tuple[int, int]:
    examples = training_examples()
    folds = stratified_folds(examples)
    total_correct = 0
    total = 0
    print("classifier: normalized warm-gold density")
    print(f"validation: {FOLDS}-fold stratified cross-validation on {TRAIN_ROOT}")
    for fold_index, validation in enumerate(folds, start=1):
        correct = 0
        confusion: Counter[tuple[str, str]] = Counter()
        for path, expected in validation:
            predicted = classify(path)
            correct += predicted == expected
            confusion[(expected, predicted)] += 1
            total += 1
        total_correct += correct
        print(f"fold {fold_index}: {correct}/{len(validation)} ({correct / len(validation):.1%})")
        print(f"  confusion: {dict(sorted(confusion.items()))}")
    print(f"overall: {total_correct}/{total} ({total_correct / total:.1%})")
    return total_correct, total


if __name__ == "__main__":
    evaluate()
