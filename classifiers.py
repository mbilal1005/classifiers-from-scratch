"""
Linear classifiers and neural networks from scratch with NumPy
(written for IN3050/IN4050 at the University of Oslo)

How to run:
    python classifiers.py              # runs Part 1, 2 and 3
    python classifiers.py 1            # runs only Part 1 (same for 2 and 3)

All printed results are written to the terminal. To save them:
    python classifiers.py > output.txt


"""

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")  # save figures to file instead of opening windows
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs  

PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# Fixed seed so the MLP weight initialisation is the same each time the script runs
np.random.seed(2024)


# ==========
# Datasets
# ==========

# Generating the dataset
X, t_multi = make_blobs(n_samples=[400, 400, 400, 400, 400],
                        centers=[[0, 1], [4, 2], [8, 1], [2, 0], [6, 0]],
                        n_features=2, random_state=2024,
                        cluster_std=[1.0, 2.0, 1.0, 0.5, 0.5])

# Shuffling the dataset
indices = np.arange(X.shape[0])
rng = np.random.RandomState(2024)
rng.shuffle(indices)

# Splitting into train (50%), validation (25%) and test (25%)
X_train = X[indices[:1000], :]
X_val = X[indices[1000:1500], :]
X_test = X[indices[1500:], :]
t_multi_train = t_multi[indices[:1000]]
t_multi_val = t_multi[indices[1000:1500]]
t_multi_test = t_multi[indices[1500:]]

# Binary set: classes 0, 1, 2 -> 0 and classes 3, 4 -> 1
t2_train = (t_multi_train >= 3).astype('int')
t2_val = (t_multi_val >= 3).astype('int')
t2_test = (t_multi_test >= 3).astype('int')


# ========================
# Shared helper functions
# ========================

def add_bias(X, bias):
    N = X.shape[0]
    biases = np.ones((N, 1)) * bias  # Make a N*1 matrix of biases
    # Concatenate the column of biases in front of the columns of X.
    return np.concatenate((biases, X), axis=1)


def accuracy(predicted, gold):
    return np.mean(predicted == gold)


def logistic(x):
    """The logistic (sigmoid) function"""
    return 1 / (1 + np.exp(-x))


def logistic_diff(y):
    """Derivative of the logistic function, written in terms of its output y"""
    return y * (1 - y)


def binary_cross_entropy(t, p):
    """Mean binary cross-entropy, Clipping avoids log(0)."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.mean(t * np.log(p) + (1 - t) * np.log(1 - p))


def softmax(z, axis=-1):
    """Numerically stable softmax """
    shifted = z - np.max(z, axis=axis, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / exp_z.sum(axis=axis, keepdims=True)


def multiclass_cross_entropy(target, probabilities):
    """Categorical cross-entropy summed over all data points"""
    probabilities = np.clip(probabilities, 1e-12, 1 - 1e-12)
    return -np.sum(target * np.log(probabilities))


def one_hot(t, n_classes=None):
    """Turn a vector of class labels 0..K-1 into a NxK one-hot matrix"""
    if n_classes is None:
        n_classes = int(t.max()) + 1
    T = np.zeros((len(t), n_classes))
    T[np.arange(len(t)), t] = 1
    return T


def plot_decision_regions(X, t, clf=[], size=(8, 6), title="Decision regions", filename=None):
    """Plot the data set (X,t) together with the decision boundary of the classifier clf.
    (extended the precode with a title and saving to file.)"""
    # The region of the plane to consider determined by X
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    # Make a prediction of the whole region
    h = 0.02  # step size in the mesh
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    # Classify each meshpoint.
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=size)

    # Put the result into a color plot
    plt.contourf(xx, yy, Z, alpha=0.2, cmap='Paired')

    plt.scatter(X[:, 0], X[:, 1], c=t, s=10.0, cmap='Paired')

    plt.xlim(xx.min(), xx.max())
    plt.ylim(yy.min(), yy.max())
    plt.title(title)
    plt.xlabel("x0")
    plt.ylabel("x1")
    if filename:
        plt.savefig(os.path.join(PLOT_DIR, filename), dpi=120, bbox_inches="tight")
    plt.close()


def plot_training_curves(clf, title, filename):
    """Plot training/validation loss in one figure and
    training/validation accuracy in another figure"""
    epochs = np.arange(1, clf.epochs_trained + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    axes[0].plot(epochs, clf.losses, label="training loss")
    if clf.val_losses:
        axes[0].plot(epochs, clf.val_losses, label="validation loss")
    axes[0].set(xlabel="epoch", ylabel="loss", title=title + ": loss")
    axes[0].legend()

    axes[1].plot(epochs, clf.accuracies, label="training accuracy")
    if clf.val_accuracies:
        axes[1].plot(epochs, clf.val_accuracies, label="validation accuracy")
    axes[1].set(xlabel="epoch", ylabel="accuracy", title=title + ": accuracy")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, filename), dpi=120, bbox_inches="tight")
    plt.close()


def print_header(text):
    print()
    print("=" * 78)
    print(text)
    print("=" * 78)


def print_grid(row_name, row_values, col_name, col_values, table, fmt="{:.3f}"):
    """Print a 2D table, e.g. validation accuracy for each (lr, epochs) pair"""
    print(f"{row_name} \\ {col_name}".ljust(14) +
          "".join(str(c).rjust(9) for c in col_values))
    for i, r in enumerate(row_values):
        print(str(r).ljust(14) +
              "".join(fmt.format(table[i][j]).rjust(9) for j in range(len(col_values))))


# =========================================================
# Base class, scaler and a small wrapper for scaled models
# =========================================================

class NumpyClassifier():
    """Common methods to all Numpy classifiers"""

    def _init_history(self):
        """Lists for storing loss and accuracy after each epoch"""
        self.losses = []
        self.accuracies = []
        self.val_losses = []
        self.val_accuracies = []
        self.epochs_trained = 0

    def _record_epoch(self, train_loss, train_acc, X_val, t_val):
        """Store loss and accuracy on the training set for this epoch, and
        calculate them on the validation set if it is given. the values are recorded
        in the forward step of each epoch, before the weight update.
        The training values are computed from the forward pass we already did."""
        self.losses.append(train_loss)
        self.accuracies.append(train_acc)
        if X_val is not None:
            self.val_losses.append(self.loss(X_val, t_val))
            self.val_accuracies.append(accuracy(self.predict(X_val), t_val))
        self.epochs_trained += 1

    def _should_stop(self, tol, n_epochs_no_update):
        """Early stopping: return True if the training loss has not improved
        by more than tol during the last n_epochs_no_update epochs.
        We keep the best loss seen so far and count epochs without
        an improvement larger than tol (the same idea as tol and
        n_iter_no_change in Scikit-Learn)."""
        loss = self.losses[-1]
        if loss < self._best_loss - tol:
            self._best_loss = loss
            self._no_update = 0
        else:
            self._no_update += 1
        return self._no_update >= n_epochs_no_update


class StandardScaler:
    """Scales each feature to mean 0 and standard deviation 1"""

    def fit(self, X):
        """Calculate the mean and standard deviation of each feature in X."""
        self.mean = X.mean(axis=0)
        # Avoid division by zero for a feature with constant value
        # (same trick as fit_scaler())
        std = X.std(axis=0)
        self.stddev = np.where(std < 1e-12, 1.0, std)
        return self

    def transform(self, X):
        """Scale X with the mean and standard deviation learned in fit()."""
        return (X - self.mean) / self.stddev

    def normalize(self, X):
        return self.fit(X).transform(X)


class MinMaxScaler:
    """Scales each feature to the interval [0, 1]"""

    def fit(self, X):
        self.min = X.min(axis=0)
        span = X.max(axis=0) - self.min
        self.span = np.where(span < 1e-12, 1.0, span)
        return self

    def transform(self, X):
        return (X - self.min) / self.span

    def normalize(self, X):
        return self.fit(X).transform(X)


class ScaledModel:
    """A trained model together with the scaler fitted on its training data.
    predict() scales the input first, so the model can be used on raw data,
   for plotting decision regions in the original feature space."""

    def __init__(self, scaler, model):
        self.scaler = scaler
        self.model = model

    def predict(self, X):
        return self.model.predict(self.scaler.transform(X))

    def predict_probability(self, X):
        return self.model.predict_probability(self.scaler.transform(X))


# The scaler is fitted on the training set only and then used unchanged on the
# validation and test sets, so no information from those sets leaks into training.
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)


# ============================
# PART 1: Linear classifiers
# ============================

class NumpyLinRegClass(NumpyClassifier):
    """Linear regression used as a classifier """

    def __init__(self, bias=-1):
        self.bias = bias

    def fit(self, X_train, t_train, lr=0.1, epochs=10):
        """X_train is a NxM matrix, N data points, M features
        t_train is avector of length N,
        the target class values for the training data
        lr is our learning rate
        """

        if self.bias:
            X_train = add_bias(X_train, self.bias)

        (N, M) = X_train.shape

        self.w = np.zeros(M)

        for epoch in range(epochs):
            prediction = X_train @ self.w
            error = prediction - t_train
            self.w -= lr / N * X_train.T @ error

    def predict(self, X, threshold=0.5):
        """X is a KxM matrix for some K>=1
        predict the value for each point in X"""
        if self.bias:
            X = add_bias(X, self.bias)
        ys = X @ self.w
        return ys > threshold


class NumpyLogReg(NumpyClassifier):
    """Binary logistic regression trained with batch gradient descent
    on the (mean) binary cross-entropy loss."""

    def __init__(self, bias=-1):
        self.bias = bias

    def fit(self, X_train, t_train, lr=0.1, epochs=1000,
            X_val=None, t_val=None, tol=1e-4, n_epochs_no_update=5):
        """X_train is a NxM matrix, t_train a vector of length N with values 0/1.
        lr: learning rate
        epochs: maximum number of epochs
        X_val, t_val: optional validation set, evaluated after each epoch
        tol, n_epochs_no_update: stop when the training loss has not improved
            by more than tol for n_epochs_no_update epochs in a row
        """
        X_train_bias = add_bias(X_train, self.bias)
        (N, M) = X_train_bias.shape

        self.w = np.zeros(M)
        self._init_history()
        self._best_loss = np.inf
        self._no_update = 0

        for e in range(epochs):
            # Forward step: probability of the positive class
            p = logistic(X_train_bias @ self.w)

            # Store loss and accuracy for this epoch
            self._record_epoch(binary_cross_entropy(t_train, p),
                               accuracy((p >= 0.5).astype(int), t_train),
                               X_val, t_val)

            # Gradient of the mean binary cross-entropy: X^T (p - t) / N
            self.w -= lr * X_train_bias.T @ (p - t_train) / N

            if self._should_stop(tol, n_epochs_no_update):
                break

    def predict_probability(self, X):
        """Probability that each point in X belongs to the positive class"""
        return logistic(add_bias(X, self.bias) @ self.w)

    def predict(self, X, threshold=0.5):
        return (self.predict_probability(X) >= threshold).astype(int)

    def loss(self, X, t):
        return binary_cross_entropy(t, self.predict_probability(X))


class NumpyOneVsRest(NumpyClassifier):
    """Multi-class classifier with one binary logistic regression per class.
    Predicts the class whose classifier gives the highest probability."""

    def __init__(self, bias=-1):
        self.bias = bias

    def fit(self, X_train, t_train, lr=0.1, epochs=1000,
            X_val=None, t_val=None, tol=1e-4, n_epochs_no_update=5):
        self.classes = np.unique(t_train)
        self.classifiers = []
        for k in self.classes:
            # Class k is the positive class, all other classes are negative
            cl = NumpyLogReg(bias=self.bias)
            cl.fit(X_train, (t_train == k).astype(int), lr=lr, epochs=epochs,
                   tol=tol, n_epochs_no_update=n_epochs_no_update)
            self.classifiers.append(cl)
        self.epochs_trained = [cl.epochs_trained for cl in self.classifiers]

    def predict_probability(self, X):
        """NxK matrix: column k is the probability given by classifier k"""
        return np.column_stack([cl.predict_probability(X) for cl in self.classifiers])

    def predict(self, X):
        return self.classes[np.argmax(self.predict_probability(X), axis=1)]

    def loss(self, X, t):
        """Mean categorical cross-entropy of the normalised one-vs-rest scores.
        The K binary probabilities do not sum to 1, so we normalise them first.
        Only used to compare settings during tuning."""
        P = self.predict_probability(X)
        P = P / P.sum(axis=1, keepdims=True)
        return multiclass_cross_entropy(one_hot(t, len(self.classes)), P) / len(t)


class NumpyMultinomialLogReg(NumpyClassifier):
    """Multinomial logistic regression (softmax classifier).
    Forward: P = softmax(X W). Loss: categorical cross-entropy.
    Gradient: X^T (P - T) / N, the same form as in the binary case"""

    def __init__(self, bias=-1):
        self.bias = bias

    def fit(self, X_train, t_train, lr=0.1, epochs=1000,
            X_val=None, t_val=None, tol=1e-4, n_epochs_no_update=5):
        X_train_bias = add_bias(X_train, self.bias)
        (N, M) = X_train_bias.shape
        self.n_classes = int(t_train.max()) + 1
        T_train = one_hot(t_train, self.n_classes)

        # One column of weights per class
        self.W = np.zeros((M, self.n_classes))
        self._init_history()
        self._best_loss = np.inf
        self._no_update = 0

        for e in range(epochs):
            # Forward step: one probability per class
            P = softmax(X_train_bias @ self.W)

            self._record_epoch(multiclass_cross_entropy(T_train, P) / N,
                               accuracy(np.argmax(P, axis=1), t_train),
                               X_val, t_val)

            # Gradient of the categorical cross-entropy (mean over N)
            self.W -= lr * X_train_bias.T @ (P - T_train) / N

            if self._should_stop(tol, n_epochs_no_update):
                break

    def predict_probability(self, X):
        return softmax(add_bias(X, self.bias) @ self.W)

    def predict(self, X):
        return np.argmax(self.predict_probability(X), axis=1)

    def loss(self, X, t):
        # multiclass_cross_entropy() sums over the data points. We divide by N
        # so the loss is a mean, like binary_cross_entropy(), and so that
        # training and validation losses (1000 vs 500 points) can be compared.
        return multiclass_cross_entropy(one_hot(t, self.n_classes),
                                        self.predict_probability(X)) / len(t)


# --------------------
# Part 1 experiments
# --------------------

def select_best(candidates, n_val):
    """candidates is a list of (validation accuracy, validation loss, settings).
    A difference of one data point (1/500 = 0.002) in validation accuracy is
    mostly noise, so all settings within one data point of the best accuracy
    are treated as equally good, and among them we choose the one with the
    lowest validation loss."""
    top = max(c[0] for c in candidates)
    close = [c for c in candidates if c[0] >= top - 1 / n_val - 1e-12]
    return min(close, key=lambda c: c[1])


def tune_linreg(Xtr, ttr, Xv, tv, lrs, epochs_list, label):
    """Grid search over learning rate and number of epochs for NumpyLinRegClass.
    Returns the table of validation accuracies and the best (lr, epochs)."""
    table = np.zeros((len(lrs), len(epochs_list)))
    candidates = []
    for i, lr in enumerate(lrs):
        for j, ep in enumerate(epochs_list):
            cl = NumpyLinRegClass()
            with np.errstate(over="ignore", invalid="ignore"):
                cl.fit(Xtr, ttr, lr=lr, epochs=ep)
                table[i, j] = accuracy(cl.predict(Xv), tv)
                # Validation MSE: the loss this classifier is trained on
                val_mse = np.mean((add_bias(Xv, cl.bias) @ cl.w - tv) ** 2)
            if np.isfinite(val_mse):
                candidates.append((table[i, j], val_mse, (lr, ep)))
    print(f"\nValidation accuracy, linear regression classifier ({label})")
    print_grid("lr", lrs, "epochs", epochs_list, table)
    acc, val_mse, (lr, ep) = select_best(candidates, len(tv))
    print(f"Best: lr={lr}, epochs={ep}, validation accuracy={acc:.3f}, "
          f"validation MSE={val_mse:.4f}")
    return table, lr, ep


def plot_lr_epoch_curves(table, lrs, epochs_list, title, filename):
    """Validation accuracy as a function of epochs, one line per learning rate"""
    plt.figure(figsize=(8, 5))
    for i, lr in enumerate(lrs):
        plt.plot(epochs_list, table[i], marker="o", label=f"lr={lr}")
    plt.xscale("log")
    plt.axhline(0.6, color="grey", linestyle="--", lw=1, label="majority class (0.6)")
    plt.xlabel("epochs (log scale)")
    plt.ylabel("validation accuracy")
    plt.title(title)
    plt.legend(fontsize=8)
    plt.savefig(os.path.join(PLOT_DIR, filename), dpi=120, bbox_inches="tight")
    plt.close()


def tune_logreg_like(model_class, Xtr, ttr, Xv, tv, lrs, tols, label,
                     max_epochs=10000, n_epochs_no_update=5):
    """Grid search over learning rate and tol for a classifier with early stopping.
    Prints validation accuracy and the number of epochs trained for each setting.
    The best setting has the highest validation accuracy; ties are broken by the
    lowest validation loss."""
    acc_table = np.zeros((len(lrs), len(tols)))
    loss_table = np.zeros((len(lrs), len(tols)))
    ep_table = np.zeros((len(lrs), len(tols)), dtype=int)
    candidates = []
    for i, lr in enumerate(lrs):
        for j, tol in enumerate(tols):
            cl = model_class()
            with np.errstate(over="ignore"):
                cl.fit(Xtr, ttr, lr=lr, epochs=max_epochs,
                       tol=tol, n_epochs_no_update=n_epochs_no_update)
                acc_table[i, j] = accuracy(cl.predict(Xv), tv)
                loss_table[i, j] = cl.loss(Xv, tv)
            ep_table[i, j] = cl.epochs_trained
            candidates.append((acc_table[i, j], loss_table[i, j], (lr, tol)))
    print(f"\nValidation accuracy ({label})")
    print_grid("lr", lrs, "tol", tols, acc_table)
    print(f"\nValidation loss ({label})")
    print_grid("lr", lrs, "tol", tols, loss_table, fmt="{:.4f}")
    print(f"\nNumber of epochs trained before early stopping ({label}, max {max_epochs})")
    print_grid("lr", lrs, "tol", tols, ep_table, fmt="{:d}")
    acc, val_loss, (lr, tol) = select_best(candidates, len(tv))
    print(f"Best ({label}): lr={lr}, tol={tol}, "
          f"validation accuracy={acc:.3f}, validation loss={val_loss:.4f}")
    return {"lr": lr, "tol": tol, "acc": acc, "val_loss": val_loss}


def tune_one_vs_rest(Xtr, ttr, Xv, tv, lrs, tols, label, max_epochs=10000):
    """Grid search for one-vs-rest (no per-epoch history, so done separately)."""
    acc_table = np.zeros((len(lrs), len(tols)))
    candidates = []
    for i, lr in enumerate(lrs):
        for j, tol in enumerate(tols):
            cl = NumpyOneVsRest()
            cl.fit(Xtr, ttr, lr=lr, epochs=max_epochs, tol=tol)
            acc_table[i, j] = accuracy(cl.predict(Xv), tv)
            candidates.append((acc_table[i, j], cl.loss(Xv, tv),
                               (lr, tol, cl.epochs_trained)))
    print(f"\nValidation accuracy, one-vs-rest ({label})")
    print_grid("lr", lrs, "tol", tols, acc_table)
    acc, val_loss, (lr, tol, eps) = select_best(candidates, len(tv))
    print(f"Best ({label}): lr={lr}, tol={tol}, validation accuracy={acc:.3f}, "
          f"validation loss={val_loss:.4f}, epochs trained per binary classifier={eps}")
    return {"lr": lr, "tol": tol, "acc": acc}


def run_part1():
    results = {}

    # 
    print_header("PART 1: Linear regression classifier, first run (precode)")
    cl = NumpyLinRegClass()
    cl.fit(X_train, t2_train, epochs=3)
    print("Accuracy on the validation set:", accuracy(cl.predict(X_val), t2_val))
    plot_decision_regions(X_train, t2_train, cl,
                          title="Linear regression classifier, lr=0.1, epochs=3",
                          filename="p1_linreg_first.png")

    # 
    print_header("PART 1: Tuning the linear regression classifier (unscaled data)")
    lrs = [0.0001, 0.001, 0.01, 0.02, 0.05, 0.1]
    epochs_list = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000]
    table, lr, ep = tune_linreg(X_train, t2_train, X_val, t2_val, lrs, epochs_list,
                                "unscaled")
    plot_lr_epoch_curves(table, lrs, epochs_list,
                         "Linear regression classifier, unscaled data",
                         "p1_linreg_tuning_unscaled.png")
    cl = NumpyLinRegClass()
    cl.fit(X_train, t2_train, lr=lr, epochs=ep)
    plot_decision_regions(X_train, t2_train, cl,
                          title=f"Linear regression classifier, lr={lr}, epochs={ep}",
                          filename="p1_linreg_best_unscaled.png")
    results["linreg_unscaled"] = {"lr": lr, "epochs": ep}

    # A larger learning rate makes the training diverge on unscaled data
    cl = NumpyLinRegClass()
    with np.errstate(over="ignore", invalid="ignore"):
        cl.fit(X_train, t2_train, lr=0.2, epochs=100)
    # (lr=0.1 is already unstable on unscaled data, see the table above)
    print(f"\nWith lr=0.2 and 100 epochs the weights become {cl.w} (divergence)")

    # 
    print_header("PART 1: Scaling")
    print("Standard scaler fitted on the training set:")
    print("  mean   =", scaler.mean)
    print("  stddev =", scaler.stddev)
    print("Scaled training set: mean =", X_train_s.mean(axis=0).round(6),
          " std =", X_train_s.std(axis=0).round(6))
    print("Scaled validation set: mean =", X_val_s.mean(axis=0).round(3),
          " std =", X_val_s.std(axis=0).round(3),
          "(close to, but not exactly, 0 and 1)")

    lrs_s = [0.001, 0.01, 0.1, 0.3, 0.5, 1.0]
    table_s, lr_s, ep_s = tune_linreg(X_train_s, t2_train, X_val_s, t2_val,
                                      lrs_s, epochs_list, "standard scaled")
    plot_lr_epoch_curves(table_s, lrs_s, epochs_list,
                         "Linear regression classifier, standard scaled data",
                         "p1_linreg_tuning_scaled.png")
    cl_s = NumpyLinRegClass()
    cl_s.fit(X_train_s, t2_train, lr=lr_s, epochs=ep_s)
    plot_decision_regions(X_train, t2_train, ScaledModel(scaler, cl_s),
                          title=f"Linear regression classifier, scaled data, "
                                f"lr={lr_s}, epochs={ep_s}",
                          filename="p1_linreg_best_scaled.png")
    results["linreg_scaled"] = {"lr": lr_s, "epochs": ep_s}

    # Min-max scaling, as an alternative
    mm = MinMaxScaler().fit(X_train)
    tune_linreg(mm.transform(X_train), t2_train, mm.transform(X_val), t2_val,
                lrs_s, epochs_list, "min-max scaled")

    # 
    print_header("PART 1: Logistic regression (binary set)")
    lrs_log = [0.001, 0.01, 0.1, 0.5, 1.0]
    tols = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    best_u = tune_logreg_like(NumpyLogReg, X_train, t2_train, X_val, t2_val,
                              lrs_log, tols, "logistic regression, unscaled")
    lrs_log_s = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]
    best_s = tune_logreg_like(NumpyLogReg, X_train_s, t2_train, X_val_s, t2_val,
                              lrs_log_s, tols, "logistic regression, scaled")

    # Best model: we use scaled data (see report). Train it again and plot curves.
    cl = NumpyLogReg()
    cl.fit(X_train_s, t2_train, lr=best_s["lr"], epochs=10000,
           X_val=X_val_s, t_val=t2_val, tol=best_s["tol"])
    print(f"\nBest logistic regression (scaled): lr={best_s['lr']}, tol={best_s['tol']}, "
          f"trained for {cl.epochs_trained} epochs")
    print(f"  final training loss {cl.losses[-1]:.4f}, accuracy {cl.accuracies[-1]:.3f}")
    print(f"  final validation loss {cl.val_losses[-1]:.4f}, "
          f"accuracy {cl.val_accuracies[-1]:.3f}")
    print("  example of predict_probability() on the first 5 validation points:",
          cl.predict_probability(X_val_s[:5]).round(3), "true classes:", t2_val[:5])

    # Check whether the curves are monotone
    d_loss = np.diff(cl.losses)
    d_vloss = np.diff(cl.val_losses)
    d_acc = np.diff(cl.accuracies)
    d_vacc = np.diff(cl.val_accuracies)
    print(f"  training loss never increases: {np.all(d_loss <= 0)}")
    print(f"  validation loss never increases: {np.all(d_vloss <= 0)}")
    print(f"  training accuracy: {np.sum(d_acc > 0)} increases, "
          f"{np.sum(d_acc < 0)} decreases")
    print(f"  validation accuracy: {np.sum(d_vacc > 0)} increases, "
          f"{np.sum(d_vacc < 0)} decreases")
    plot_training_curves(cl, "Logistic regression", "p1_logreg_curves.png")
    plot_decision_regions(X_train, t2_train, ScaledModel(scaler, cl),
                          title=f"Logistic regression, scaled data, lr={best_s['lr']}, "
                                f"tol={best_s['tol']}",
                          filename="p1_logreg_best.png")
    results["logreg"] = {"lr": best_s["lr"], "tol": best_s["tol"], "scaled": True}

    # 
    print_header("PART 1: One-vs-rest logistic regression (multi-class set)")
    lrs_m = [0.01, 0.1, 0.5, 1.0, 2.0]
    tols_m = [1e-3, 1e-4, 1e-5, 1e-6]
    tune_one_vs_rest(X_train, t_multi_train, X_val, t_multi_val,
                     [0.001, 0.01, 0.05, 0.1], tols_m, "unscaled")
    best_ovr = tune_one_vs_rest(X_train_s, t_multi_train, X_val_s, t_multi_val,
                                lrs_m, tols_m, "scaled")
    ovr = NumpyOneVsRest()
    ovr.fit(X_train_s, t_multi_train, lr=best_ovr["lr"], epochs=10000, tol=best_ovr["tol"])
    plot_decision_regions(X_train, t_multi_train, ScaledModel(scaler, ovr),
                          title=f"One-vs-rest logistic regression, lr={best_ovr['lr']}, "
                                f"tol={best_ovr['tol']}",
                          filename="p1_one_vs_rest.png")
    results["ovr"] = {"lr": best_ovr["lr"], "tol": best_ovr["tol"], "scaled": True}

    # 
    print_header("PART 1: Multinomial logistic regression (softmax)")
    tune_logreg_like(NumpyMultinomialLogReg, X_train, t_multi_train, X_val, t_multi_val,
                     [0.001, 0.01, 0.05, 0.1], tols_m, "softmax, unscaled")
    best_sm = tune_logreg_like(NumpyMultinomialLogReg, X_train_s, t_multi_train,
                               X_val_s, t_multi_val, lrs_m, tols_m, "softmax, scaled")
    sm = NumpyMultinomialLogReg()
    sm.fit(X_train_s, t_multi_train, lr=best_sm["lr"], epochs=10000,
           X_val=X_val_s, t_val=t_multi_val, tol=best_sm["tol"])
    print(f"\nBest softmax classifier trained for {sm.epochs_trained} epochs")
    plot_training_curves(sm, "Softmax classifier", "p1_softmax_curves.png")
    plot_decision_regions(X_train, t_multi_train, ScaledModel(scaler, sm),
                          title=f"Multinomial logistic regression, lr={best_sm['lr']}, "
                                f"tol={best_sm['tol']}",
                          filename="p1_softmax.png")
    results["softmax"] = {"lr": best_sm["lr"], "tol": best_sm["tol"], "scaled": True}

    print(f"\nComparison on the validation set: one-vs-rest {best_ovr['acc']:.3f}, "
          f"softmax {best_sm['acc']:.3f}")
    return results


# ====================================
# PART 2: Multi-layer neural networks
# ====================================

class MLPBinaryLinRegClass(NumpyClassifier):
    """A multi-layer neural network with one hidden layer."""

    def __init__(self, bias=-1, dim_hidden=6):
        """Intialize the hyperparameters"""
        self.bias = bias
        # Dimensionality of the hidden layer
        self.dim_hidden = dim_hidden

        self.activ = logistic

        self.activ_diff = logistic_diff

    def forward(self, X):
        """Perform one forward step.
        X already has the bias column (see fit() and predict()).
        Return a pair consisting of the outputs of the hidden_layer
        and the outputs on the final layer"""
        # Hidden layer: weighted sum followed by the logistic activation
        hidden_activations = self.activ(X @ self.weights1)
        # Add the bias as an extra "hidden node" with constant value, so the
        # first row of weights2 works as the bias of the output node.
        # (fit() expects this column, see hidden_outs[:, 1:] below)
        hidden_outs = add_bias(hidden_activations, self.bias)
        # Output layer: linear, like the linear regression classifier
        outputs = hidden_outs @ self.weights2
        return hidden_outs, outputs

    def fit(self, X_train, t_train, lr=0.001, epochs=100):
        """Initialize the weights. Train *epochs* many epochs.

        X_train is a NxM matrix, N data points, M features
        t_train is a vector of length N of targets values for the training data,
        where the values are 0 or 1.
        lr is the learning rate
        """
        self.lr = lr

        # Turn t_train into a column vector, a N*1 matrix:
        T_train = t_train.reshape(-1, 1)

        dim_in = X_train.shape[1]
        dim_out = T_train.shape[1]

        # Initialize the weights
        self.weights1 = (np.random.rand(
            dim_in + 1,
            self.dim_hidden) * 2 - 1) / np.sqrt(dim_in)
        self.weights2 = (np.random.rand(
            self.dim_hidden + 1,
            dim_out) * 2 - 1) / np.sqrt(self.dim_hidden)
        X_train_bias = add_bias(X_train, self.bias)

        for e in range(epochs):
            # One epoch
            # The forward step:
            hidden_outs, outputs = self.forward(X_train_bias)
            # The delta term on the output node:
            out_deltas = (outputs - T_train)
            # The delta terms at the output of the hidden layer:
            hiddenout_diffs = out_deltas @ self.weights2.T
            # The deltas at the input to the hidden layer:
            hiddenact_deltas = (hiddenout_diffs[:, 1:] *
                                self.activ_diff(hidden_outs[:, 1:]))

            # Update the weights:
            self.weights2 -= self.lr * hidden_outs.T @ out_deltas
            self.weights1 -= self.lr * X_train_bias.T @ hiddenact_deltas

    def predict(self, X):
        """Predict the class for the members of X"""
        Z = add_bias(X, self.bias)
        forw = self.forward(Z)[1]
        score = forw[:, 0]
        return (score > 0.5)


class MLPBinaryLogReg(NumpyClassifier):
    """Improved binary MLP with one hidden layer.
    The output node uses the logistic function and the network is trained on the
    mean binary cross-entropy.
    The bias is handled as an extra input with value -1, as in the precode."""

    def __init__(self, bias=-1, dim_hidden=6):
        self.bias = bias
        self.dim_hidden = dim_hidden
        self.activ = logistic
        self.activ_diff = logistic_diff

    def forward(self, X):
        """X has the bias column. Returns hidden outputs (with bias column)
        and the output probabilities (Nx1)."""
        hidden_outs = add_bias(self.activ(X @ self.weights1), self.bias)
        outputs = logistic(hidden_outs @ self.weights2)
        return hidden_outs, outputs

    def fit(self, X_train, t_train, lr=0.1, epochs=10000,
            X_val=None, t_val=None, tol=1e-5, n_epochs_no_update=20):
        """X_train: NxM matrix, t_train: vector of 0/1 of length N.
        lr: learning rate, epochs: maximum number of epochs.
        X_val, t_val: optional validation set, evaluated after each epoch.
        tol, n_epochs_no_update: early stopping, see NumpyClassifier._should_stop()
            The default n_epochs_no_update is 20 and not 5: with a large learning
            rate the loss of the network can jump up and down during the first
            epochs, and with 5 epochs some runs stopped after fewer than 10 epochs.
        """
        T_train = t_train.reshape(-1, 1)
        N, dim_in = X_train.shape
        dim_out = T_train.shape[1]

        # Same initialisation as in the precode
        self.weights1 = (np.random.rand(dim_in + 1, self.dim_hidden) * 2 - 1) / np.sqrt(dim_in)
        self.weights2 = (np.random.rand(self.dim_hidden + 1, dim_out) * 2 - 1) / np.sqrt(self.dim_hidden)
        X_train_bias = add_bias(X_train, self.bias)

        self._init_history()
        self._best_loss = np.inf
        self._no_update = 0

        for e in range(epochs):
            # Forward step
            hidden_outs, outputs = self.forward(X_train_bias)

            self._record_epoch(binary_cross_entropy(T_train, outputs),
                               accuracy((outputs[:, 0] >= 0.5).astype(int), t_train),
                               X_val, t_val)

            # Backward step: with logistic output and cross-entropy
            # the delta at the output node is simply (prediction - target).
            # We divide by N because the loss is the mean over the data points.
            out_deltas = (outputs - T_train) / N
            # Send the deltas back through weights2 (skip the bias node)
            hiddenout_diffs = out_deltas @ self.weights2.T
            hiddenact_deltas = (hiddenout_diffs[:, 1:] *
                                self.activ_diff(hidden_outs[:, 1:]))

            # Gradient descent update
            self.weights2 -= lr * hidden_outs.T @ out_deltas
            self.weights1 -= lr * X_train_bias.T @ hiddenact_deltas

            if self._should_stop(tol, n_epochs_no_update):
                break

    def predict_probability(self, X):
        """Probability of the positive class for each point in X"""
        return self.forward(add_bias(X, self.bias))[1][:, 0]

    def predict(self, X, threshold=0.5):
        return (self.predict_probability(X) >= threshold).astype(int)

    def loss(self, X, t):
        return binary_cross_entropy(t, self.predict_probability(X))


class MLPMultiClass(NumpyClassifier):
    """Multi-class MLP with one hidden layer (logistic activation) and a
    softmax output layer with one node per class. Trained on the mean
    categorical cross-entropy. With softmax and cross-entropy the delta at the
    output layer is again (P - T), so backpropagation is the same as in the
    binary network, only with K output nodes."""

    def __init__(self, bias=-1, dim_hidden=6):
        self.bias = bias
        self.dim_hidden = dim_hidden
        self.activ = logistic
        self.activ_diff = logistic_diff

    def forward(self, X):
        hidden_outs = add_bias(self.activ(X @ self.weights1), self.bias)
        outputs = softmax(hidden_outs @ self.weights2)
        return hidden_outs, outputs

    def fit(self, X_train, t_train, lr=0.1, epochs=10000,
            X_val=None, t_val=None, tol=1e-5, n_epochs_no_update=20):
        N, dim_in = X_train.shape
        self.n_classes = int(t_train.max()) + 1
        T_train = one_hot(t_train, self.n_classes)
        dim_out = self.n_classes

        self.weights1 = (np.random.rand(dim_in + 1, self.dim_hidden) * 2 - 1) / np.sqrt(dim_in)
        self.weights2 = (np.random.rand(self.dim_hidden + 1, dim_out) * 2 - 1) / np.sqrt(self.dim_hidden)
        X_train_bias = add_bias(X_train, self.bias)

        self._init_history()
        self._best_loss = np.inf
        self._no_update = 0

        for e in range(epochs):
            hidden_outs, outputs = self.forward(X_train_bias)

            self._record_epoch(multiclass_cross_entropy(T_train, outputs) / N,
                               accuracy(np.argmax(outputs, axis=1), t_train),
                               X_val, t_val)

            out_deltas = (outputs - T_train) / N
            hiddenout_diffs = out_deltas @ self.weights2.T
            hiddenact_deltas = (hiddenout_diffs[:, 1:] *
                                self.activ_diff(hidden_outs[:, 1:]))

            self.weights2 -= lr * hidden_outs.T @ out_deltas
            self.weights1 -= lr * X_train_bias.T @ hiddenact_deltas

            if self._should_stop(tol, n_epochs_no_update):
                break

    def predict_probability(self, X):
        """NxK matrix of class probabilities"""
        return self.forward(add_bias(X, self.bias))[1]

    def predict(self, X):
        return np.argmax(self.predict_probability(X), axis=1)

    def loss(self, X, t):
        return multiclass_cross_entropy(one_hot(t, self.n_classes),
                                        self.predict_probability(X)) / len(t)


# --------------------
# Part 2 experiments
# --------------------

def tune_mlp(model_class, Xtr, ttr, Xv, tv, lrs, dims, tols, label,
             max_epochs=10000, seed=0):
    """Grid search over lr, dim_hidden and tol for an MLP with early stopping.
    The random seed is set before each run, so all settings start from the
    same kind of random initialisation and the search can be repeated."""
    candidates = []
    print(f"\nValidation accuracy / validation loss / epochs trained ({label}, "
          f"max {max_epochs} epochs)")
    print("dim_hidden".ljust(12) + "lr".ljust(8) +
          "".join(f"tol={t}".rjust(24) for t in tols))
    for dim in dims:
        for lr in lrs:
            row = []
            for tol in tols:
                np.random.seed(seed)
                cl = model_class(dim_hidden=dim)
                with np.errstate(over="ignore"):
                    cl.fit(Xtr, ttr, lr=lr, epochs=max_epochs, tol=tol)
                acc = accuracy(cl.predict(Xv), tv)
                vloss = cl.loss(Xv, tv)
                candidates.append((acc, vloss, (lr, dim, tol, cl.epochs_trained)))
                row.append(f"{acc:.3f} / {vloss:.3f} / {cl.epochs_trained:>5d}")
            print(str(dim).ljust(12) + str(lr).ljust(8) + "".join(r.rjust(24) for r in row))
    acc, vloss, (lr, dim, tol, eps) = select_best(candidates, len(tv))
    print(f"Best ({label}): lr={lr}, dim_hidden={dim}, tol={tol}, "
          f"validation accuracy={acc:.3f}, validation loss={vloss:.4f}, epochs={eps}")
    return {"lr": lr, "dim_hidden": dim, "tol": tol, "acc": acc}


def repeated_runs(model_class, settings, Xtr, ttr, Xv, tv, n_runs=10, max_epochs=10000):
    """Train n_runs times with different random initialisations and report
    mean and standard deviation of the accuracies."""
    train_accs, val_accs, epochs = [], [], []
    for run in range(n_runs):
        np.random.seed(100 + run)
        cl = model_class(dim_hidden=settings["dim_hidden"])
        cl.fit(Xtr, ttr, lr=settings["lr"], epochs=max_epochs, tol=settings["tol"])
        train_accs.append(accuracy(cl.predict(Xtr), ttr))
        val_accs.append(accuracy(cl.predict(Xv), tv))
        epochs.append(cl.epochs_trained)
    print(f"{'run':>4} {'train acc':>10} {'val acc':>10} {'epochs':>8}")
    for i in range(n_runs):
        print(f"{i + 1:>4} {train_accs[i]:>10.3f} {val_accs[i]:>10.3f} {epochs[i]:>8d}")
    print(f"Training accuracy:   mean {np.mean(train_accs):.4f}, std {np.std(train_accs):.4f}")
    print(f"Validation accuracy: mean {np.mean(val_accs):.4f}, std {np.std(val_accs):.4f}")
    print(f"Epochs trained:      mean {np.mean(epochs):.0f}, std {np.std(epochs):.0f}")
    return val_accs


def run_part2():
    results = {}

    # 
    print_header("PART 2: First non-linear classifier (MLP with linear output)")
    # fit() in the precode does not divide the gradient by N, so the
    # learning rate must be about N=1000 times smaller than for the other models.
    lrs = [0.0001, 0.0005, 0.001, 0.002]
    epochs_list = [100, 1000, 3000, 10000]
    for X_tr, X_v, label in [(X_train, X_val, "unscaled"), (X_train_s, X_val_s, "scaled")]:
        table = np.zeros((len(lrs), len(epochs_list)))
        for i, lr in enumerate(lrs):
            for j, ep in enumerate(epochs_list):
                np.random.seed(0)
                cl = MLPBinaryLinRegClass(dim_hidden=6)
                with np.errstate(over="ignore", invalid="ignore"):
                    cl.fit(X_tr, t2_train, lr=lr, epochs=ep)
                    table[i, j] = accuracy(cl.predict(X_v), t2_val)
        print(f"\nValidation accuracy, MLP with linear output, dim_hidden=6 ({label})")
        print_grid("lr", lrs, "epochs", epochs_list, table)

    # Also try a larger hidden layer on scaled data
    table = np.zeros((len(lrs), len(epochs_list)))
    for i, lr in enumerate(lrs):
        for j, ep in enumerate(epochs_list):
            np.random.seed(0)
            cl = MLPBinaryLinRegClass(dim_hidden=12)
            with np.errstate(over="ignore", invalid="ignore"):
                cl.fit(X_train_s, t2_train, lr=lr, epochs=ep)
                table[i, j] = accuracy(cl.predict(X_val_s), t2_val)
    print("\nValidation accuracy, MLP with linear output, dim_hidden=12 (scaled)")
    print_grid("lr", lrs, "epochs", epochs_list, table)

    np.random.seed(0)
    first_mlp = MLPBinaryLinRegClass(dim_hidden=6)
    first_mlp.fit(X_train_s, t2_train, lr=0.001, epochs=10000)
    print(f"\nChosen first MLP: dim_hidden=6, lr=0.001, epochs=10000 (scaled): "
          f"validation accuracy {accuracy(first_mlp.predict(X_val_s), t2_val):.3f}")
    plot_decision_regions(X_train, t2_train, ScaledModel(scaler, first_mlp),
                          title="MLP with linear output, dim_hidden=6, lr=0.001, "
                                "epochs=10000",
                          filename="p2_first_mlp.png")

    # 
    print_header("PART 2: Improved binary MLP (logistic output, cross-entropy)")
    best = tune_mlp(MLPBinaryLogReg, X_train_s, t2_train, X_val_s, t2_val,
                    lrs=[1.0, 2.0, 5.0], dims=[3, 6, 12, 24],
                    tols=[1e-4, 1e-5, 1e-6], label="binary MLP, scaled")
    print("\nThe same search on unscaled data (smaller grid):")
    tune_mlp(MLPBinaryLogReg, X_train, t2_train, X_val, t2_val,
             lrs=[0.1, 0.5, 1.0], dims=[6, 12], tols=[1e-5],
             label="binary MLP, unscaled")

    np.random.seed(0)
    mlp = MLPBinaryLogReg(dim_hidden=best["dim_hidden"])
    mlp.fit(X_train_s, t2_train, lr=best["lr"], epochs=10000,
            X_val=X_val_s, t_val=t2_val, tol=best["tol"])
    print(f"\nBest binary MLP trained for {mlp.epochs_trained} epochs")
    print(f"  final training loss {mlp.losses[-1]:.4f}, accuracy {mlp.accuracies[-1]:.3f}")
    print(f"  final validation loss {mlp.val_losses[-1]:.4f}, "
          f"accuracy {mlp.val_accuracies[-1]:.3f}")
    print("  predict_probability() on the first 5 validation points:",
          mlp.predict_probability(X_val_s[:5]).round(3), "true classes:", t2_val[:5])
    print(f"  training loss never increases: {np.all(np.diff(mlp.losses) <= 0)}")
    print(f"  validation loss never increases: {np.all(np.diff(mlp.val_losses) <= 0)}")
    plot_training_curves(mlp, "Binary MLP", "p2_mlp_curves.png")
    plot_decision_regions(X_train, t2_train, ScaledModel(scaler, mlp),
                          title=f"Binary MLP, dim_hidden={best['dim_hidden']}, "
                                f"lr={best['lr']}, tol={best['tol']}",
                          filename="p2_mlp_best.png")

    print("\n10 runs with the best settings and different random initialisations:")
    repeated_runs(MLPBinaryLogReg, best, X_train_s, t2_train, X_val_s, t2_val)
    results["mlp_binary"] = best

    # 
    print_header("PART 2: Multi-class neural network")
    # with two classes the network should behave like the binary MLP.
    # (With two softmax outputs the gradient is about twice as large as with one
    # logistic output, so the same lr gives a larger effective step.)
    np.random.seed(0)
    check = MLPMultiClass(dim_hidden=best["dim_hidden"])
    check.fit(X_train_s, t2_train, lr=best["lr"], epochs=10000, tol=best["tol"])
    print(f"Sanity check on (X, t2) with the binary settings: validation accuracy "
          f"{accuracy(check.predict(X_val_s), t2_val):.3f} "
          f"(binary MLP: {accuracy(mlp.predict(X_val_s), t2_val):.3f})")

    best_m = tune_mlp(MLPMultiClass, X_train_s, t_multi_train, X_val_s, t_multi_val,
                      lrs=[1.0, 2.0, 5.0], dims=[3, 6, 12, 24],
                      tols=[1e-4, 1e-5, 1e-6], label="multi-class MLP, scaled")
    np.random.seed(0)
    mlp_m = MLPMultiClass(dim_hidden=best_m["dim_hidden"])
    mlp_m.fit(X_train_s, t_multi_train, lr=best_m["lr"], epochs=10000,
              X_val=X_val_s, t_val=t_multi_val, tol=best_m["tol"])
    print(f"\nBest multi-class MLP trained for {mlp_m.epochs_trained} epochs, "
          f"validation accuracy {mlp_m.val_accuracies[-1]:.3f}")
    plot_training_curves(mlp_m, "Multi-class MLP", "p2_mlp_multi_curves.png")
    plot_decision_regions(X_train, t_multi_train, ScaledModel(scaler, mlp_m),
                          title=f"Multi-class MLP, dim_hidden={best_m['dim_hidden']}, "
                                f"lr={best_m['lr']}, tol={best_m['tol']}",
                          filename="p2_mlp_multi.png")
    print("\n10 runs with the best settings:")
    repeated_runs(MLPMultiClass, best_m, X_train_s, t_multi_train, X_val_s, t_multi_val)
    results["mlp_multi"] = best_m
    return results


# ======================
# PART 3: Final testing
# ======================

# The best settings found on the validation set in Part 1 and Part 2
# (see the "Best ..." lines in the output of Part 1 and 2).
# They are written here so Part 3 can be run on its own.
BEST = {
    "linreg":     {"lr": 1.0, "epochs": 1},                        # scaled data
    "logreg":     {"lr": 5.0, "tol": 1e-6},                        # scaled data
    "mlp_binary": {"lr": 5.0, "dim_hidden": 12, "tol": 1e-6},      # scaled data
    "ovr":        {"lr": 2.0, "tol": 1e-5},                        # scaled data
    "softmax":    {"lr": 2.0, "tol": 1e-3},                        # scaled data
    "mlp_multi":  {"lr": 5.0, "dim_hidden": 12, "tol": 1e-4},      # scaled data
}


def precision_recall(predicted, gold, positive=1):
    """Precision and recall for the class `positive`"""
    predicted = np.asarray(predicted).astype(int)
    tp = np.sum((predicted == positive) & (gold == positive))
    fp = np.sum((predicted == positive) & (gold != positive))
    fn = np.sum((predicted != positive) & (gold == positive))
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    return precision, recall


def confusion_matrix(predicted, gold, n_classes):
    """Rows: true class, columns: predicted class"""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for g, p in zip(gold, np.asarray(predicted).astype(int)):
        cm[g, p] += 1
    return cm


def evaluation_table(models, splits):
    """models: list of (name, model), splits: list of (name, X, t).
    Prints a table with accuracy for each model (rows) and split (columns)."""
    print("".ljust(30) + "".join(name.rjust(12) for name, _, _ in splits))
    table = {}
    for mname, model in models:
        accs = [accuracy(np.asarray(model.predict(Xs)).astype(int), ts) for _, Xs, ts in splits]
        table[mname] = accs
        print(mname.ljust(30) + "".join(f"{a:.3f}".rjust(12) for a in accs))
    return table


def run_part3():
    print_header("PART 3: Final testing")
    print("Settings used (all models trained on the standard scaled training set):")
    for name, settings in BEST.items():
        print(f"  {name}: {settings}")

    # Raw data; ScaledModel scales with the scaler fitted on the training set
    splits = [("train", X_train, None), ("validation", X_val, None), ("test", X_test, None)]

    # 
    print_header("PART 3: Binary task (X, t2)")
    linreg = NumpyLinRegClass()
    linreg.fit(X_train_s, t2_train, lr=BEST["linreg"]["lr"], epochs=BEST["linreg"]["epochs"])

    logreg = NumpyLogReg()
    logreg.fit(X_train_s, t2_train, lr=BEST["logreg"]["lr"], epochs=10000,
               tol=BEST["logreg"]["tol"])

    np.random.seed(0)
    mlp = MLPBinaryLogReg(dim_hidden=BEST["mlp_binary"]["dim_hidden"])
    mlp.fit(X_train_s, t2_train, lr=BEST["mlp_binary"]["lr"], epochs=10000,
            tol=BEST["mlp_binary"]["tol"])

    models = [("Linear regression", ScaledModel(scaler, linreg)),
              ("Logistic regression", ScaledModel(scaler, logreg)),
              ("MLP (binary)", ScaledModel(scaler, mlp))]
    splits = [("train", X_train, t2_train), ("validation", X_val, t2_val),
              ("test", X_test, t2_test)]
    print("\nAccuracy")
    evaluation_table(models, splits)

    print("\nPrecision / recall for class 1")
    print("".ljust(30) + "".join(name.rjust(18) for name, _, _ in splits))
    for mname, model in models:
        cells = []
        for _, Xs, ts in splits:
            p, r = precision_recall(model.predict(Xs), ts)
            cells.append(f"{p:.3f} / {r:.3f}")
        print(mname.ljust(30) + "".join(c.rjust(18) for c in cells))

    print("\nShare of class 1 in each split: "
          f"train {t2_train.mean():.3f}, validation {t2_val.mean():.3f}, "
          f"test {t2_test.mean():.3f}")

    # 
    print_header("PART 3: Multi-class task (X, t_multi)")
    ovr = NumpyOneVsRest()
    ovr.fit(X_train_s, t_multi_train, lr=BEST["ovr"]["lr"], epochs=10000,
            tol=BEST["ovr"]["tol"])

    sm = NumpyMultinomialLogReg()
    sm.fit(X_train_s, t_multi_train, lr=BEST["softmax"]["lr"], epochs=10000,
           tol=BEST["softmax"]["tol"])

    np.random.seed(0)
    mlp_m = MLPMultiClass(dim_hidden=BEST["mlp_multi"]["dim_hidden"])
    mlp_m.fit(X_train_s, t_multi_train, lr=BEST["mlp_multi"]["lr"], epochs=10000,
              tol=BEST["mlp_multi"]["tol"])

    models = [("One-vs-rest log. regression", ScaledModel(scaler, ovr)),
              ("Multinomial log. regression", ScaledModel(scaler, sm)),
              ("MLP (multi-class)", ScaledModel(scaler, mlp_m))]
    splits = [("train", X_train, t_multi_train), ("validation", X_val, t_multi_val),
              ("test", X_test, t_multi_test)]
    print("\nAccuracy")
    evaluation_table(models, splits)

    for mname, model in models:
        print(f"\nConfusion matrix on the test set, {mname} (rows: true, columns: predicted)")
        cm = confusion_matrix(model.predict(X_test), t_multi_test, 5)
        print("      " + "".join(f"{k:>6d}" for k in range(5)))
        for k in range(5):
            print(f"{k:>6d}" + "".join(f"{v:>6d}" for v in cm[k]))


# ======
# Main
# ======

if __name__ == "__main__":
    parts = sys.argv[1:] or ["1", "2", "3"]
    if "1" in parts:
        part1_results = run_part1()
    if "2" in parts:
        part2_results = run_part2()
    if "3" in parts:
        run_part3()
