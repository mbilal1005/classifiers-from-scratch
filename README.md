# Classifiers from scratch with NumPy

Linear regression, logistic regression, softmax and a neural network (MLP), all implemented by hand with NumPy and compared on the same data. No ML library is used for training. scikit-learn is only used to generate the dataset.
Written for IN3050/IN4050 (Introduction to Artificial Intelligence and Machine Learning) at the University of Oslo.

![Decision regions of the multi-class neural network](plots/p2_mlp_multi.png)

## The data

2 000 points in 2D from five clusters with different spread, split 50/25/25 into training, validation and test sets. There are two tasks:

- **Binary:** clusters 0, 1 and 2 against clusters 3 and 4. The two classes overlap, and no straight line separates them.
- **Multi-class:** predict which of the five clusters a point belongs to.

## What is implemented

- Linear regression used as a classifier
- Logistic regression with cross-entropy loss and early stopping
- One-vs-rest logistic regression and multinomial (softmax) logistic regression for the multi-class task
- A multi-layer perceptron with one hidden layer and backpropagation, first with a linear output and then with logistic and softmax outputs
- Standard and min-max scaling, fitted on the training set only
- Learning rate, hidden layer size and early-stopping tolerance tuned on the validation set
- Accuracy, precision, recall and confusion matrices

## Results on the test set

| Binary task | Accuracy |
|---|---|
| Linear regression | 0.726 |
| Logistic regression | 0.728 |
| MLP, 12 hidden nodes | **0.902** |

| Multi-class task | Accuracy |
|---|---|
| One-vs-rest logistic regression | 0.830 |
| Softmax regression | 0.832 |
| MLP, 12 hidden nodes | **0.838** |

The linear models can only draw a straight line, so they stop at about 73 % on the binary task. The MLP learns a curved boundary around the two small clusters and gets to 90 %. On the multi-class task the gap is small, because most of the errors come from the wide cluster that overlaps all the others.

Scaling made a big difference to training. Unscaled, linear regression needed thousands of epochs and diverged with a learning rate of 0.2. Scaled, it reached the same accuracy after one epoch.

| Logistic regression | MLP |
|---|---|
| ![Logistic regression decision boundary](plots/p1_logreg_best.png) | ![MLP decision boundary](plots/p2_mlp_best.png) |

## Run it

```
pip install -r requirements.txt
python3 classifiers.py        # all three parts, takes about 5-6 minutes
python3 classifiers.py 2      # only part 2 (same for 1 and 3)
```

Plots are saved to `plots/`. The full output from one run, with every tuning table, is in `output.txt`.
