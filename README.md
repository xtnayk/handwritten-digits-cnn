# Handwritten Digit Classification with a NumPy CNN

**Question:** Does a convolutional model beat an ordinary linear classifier on tiny handwritten images? Train both and compare the same held-out digits. No GPU or dataset download needed.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --quick
python train.py --out results/my_run.json
python -m unittest -v
```

## Data and design

- **Dataset:** scikit-learn's bundled [Optical Recognition of Handwritten Digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), 1,797 labeled grayscale images, roughly balanced across digits 0–9. Each image is 8×8 pixels with intensities 0–16. Pixel values are scaled by the known range, not estimated from test data.
- **Protocol:** seeded, stratified 75/25 split (1,347 train, 450 test). Both classifiers use precisely the same split. An ordinary logistic classifier sees flattened pixels; the CNN learns 12 shared 3×3 filters, then applies a ReLU and a 10-class head. Both the filters and the head are trained with cross-entropy; NumPy makes the gradients inspectable.
- **Readout:** accuracy, macro-F1, training loss, and a confusion matrix (rows = true class, columns = predicted class). The rounded percentages below are for the fixed split, not a confidence interval.

## Verified CPU run

| Model | Held-out accuracy | Held-out macro-F1 |
| --- | ---: | ---: |
| Logistic regression | 96.22% | 96.20% |
| CNN, 35 epochs | 96.89% | 96.84% |

Source: [seed-42 JSON](results/seed42.json). The five-epoch quick run was 93.78% accurate. The full run's CNN cross-entropy moved from 1.81 to 0.063. The difference with the baseline is three extra correct examples on this split, so this is not strong evidence that this CNN generalizes better.

## What to build next

Try a small translation stress test using the fixed test images (shift one pixel, pad without wrapping). Keep the original held-out result untouched. Compare the accuracy drop in the two models, then train a separate CNN with translations applied only to training images. The default run does not tune on the test set. For larger experiments, add a validation split and reserve the test set until architecture choices are final.

Local dependencies: NumPy, scikit-learn, and threadpoolctl (a scikit-learn dependency).

## Credits

This portfolio implementation was prepared with AI assistance. It uses the handwritten digits dataset distributed by scikit-learn.
