import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss


def make_gb_model(lr=0.1, max_depth=3, max_leaf_nodes=None,
                  min_samples_leaf=20, l2=0.0):
    """
    Create a histogram-based gradient boosting classifier
    for Fashion-MNIST classification.

    Parameters
    ----------
    lr : float
        Learning rate controlling the contribution of each tree.
    max_depth : int or None
        Maximum depth of each decision tree.
    max_leaf_nodes : int or None
        Maximum number of leaf nodes per tree.
        None means no explicit limit.
    min_samples_leaf : int
        Minimum number of training samples in each leaf.
    l2 : float
        L2 regularization strength for leaf values.

    Returns
    -------
    model : HistGradientBoostingClassifier
        Gradient boosting classifier initialized with the
        specified hyperparameters.

    References
    ----------
    Scikit-learn documentation:
    https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html
    """

    return HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=lr,
        max_iter=1, # Start with one boosting iteration; increased gradually in run_cv_gb()
        max_depth=max_depth,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2,
        warm_start=True, # Keep previously trained trees when max_iter increases between fit() calls
        early_stopping=False, # Early stopping is handled in run_cv_gb()
        random_state=2026
    )


def run_cv_gb(Xtr, ytr, lr=0.1, max_depth=3,
              max_leaf_nodes=None, min_samples_leaf=20,
              l2=0.0, max_iter=500):

    """
    Perform stratified 5-fold cross-validation for Gradient Boosting,
    using early stopping based on the mean validation loss across folds.

    Parameters
    ----------
    Xtr : ndarray, shape (n_samples, 28, 28)
        Training images.
    ytr : ndarray, shape (n_samples,)
        Integer class labels (0-9).
    lr : float
        Learning rate controlling the contribution of each boosting iteration.
    max_depth : int or None
        Maximum depth of each decision tree.
    max_leaf_nodes : int or None
        Maximum number of leaf nodes per tree.
    min_samples_leaf : int
        Minimum number of training samples in each leaf.
    l2 : float
        L2 regularization strength for leaf values.
    max_iter : int
        Maximum number of boosting iterations.

    Returns
    -------
    best_loss : float
        Lowest mean validation cross-entropy loss across the five folds.
    best_iter : int
        Boosting iteration at which the lowest mean validation loss was achieved.

    LLM-assisted
    ------------
    Tool: OpenAI ChatGPT.
    Role: Suggested code implementations and loop structures based
        on the authors' design of the cross-validation procedure.
    Modifications: The authors designed the overall procedure,
        wrote parts of the code, and specified how folds, boosting
        iterations, validation loss, and early stopping should be
        handled. Selected LLM suggestions were reviewed, adapted,
        and integrated into the final implementation.
    """

    cv = StratifiedKFold(5, shuffle=True, random_state=2026)
    folds = []

    for train_idx, val_idx in cv.split(Xtr, ytr):
        X_train, X_val = Xtr[train_idx], Xtr[val_idx]
        y_train, y_val = ytr[train_idx], ytr[val_idx]

        # Not necessary to standardize for decision trees but done here to keep method as identical as possible to FFNN and CNN methods
        mean, std = X_train.mean(), X_train.std()
        X_train = ((X_train - mean) / std).astype("float32").reshape(len(train_idx), -1) # Convert to float32 to reduce memory usage
        X_val = ((X_val - mean) / std).astype("float32").reshape(len(val_idx), -1) 

        model = make_gb_model(lr, max_depth, max_leaf_nodes,
                              min_samples_leaf, l2)

        folds.append((model, X_train, y_train, X_val, y_val))

    best_loss, best_iter, patience = np.inf, 0, 0

    for iteration in range(1, max_iter + 1):
        losses = []

        for model, X_train, y_train, X_val, y_val in folds:
            # Add one boosting iteration without restarting
            model.set_params(max_iter=iteration)
            model.fit(X_train, y_train)

            probabilities = model.predict_proba(X_val) # gives probability for each of the ten classes
            losses.append(log_loss(y_val, probabilities) # cross-entropy loss
)

        mean_loss = np.mean(losses)
        if iteration % 10 == 0: #prints every tenth iteration
            print(f"Iteration {iteration}: mean val loss = {mean_loss:.4f}")

        if mean_loss < best_loss:
            best_loss, best_iter, patience = mean_loss, iteration, 0
        else:
            patience += 1

        if patience >= 10: # 10 instead of 3 because model can improve slowly
            break

    print(f"Stopped at iteration {iteration}, best iteration: {best_iter}")
    return float(best_loss), best_iter