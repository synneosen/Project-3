import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import StratifiedKFold


def make_model(lr=1e-3, dropout=0.5, kernel_size=3, conv_layers=2, dense_units=1024):
    """
    Create and compile a convolutional neural network for Fashion-MNIST
    classification.

    Parameters
    ----------
    lr : float
        Learning rate for the Adam optimizer.
    dropout : float
        Dropout rate applied after the dense hidden layer.
    kernel_size : int
        Size of the convolutional kernels.
    conv_layers : int
        Number of convolutional layers (1 or 2).
    dense_units : int
        Number of neurons in the dense hidden layer.

    Returns
    -------
    model : keras.Sequential
        Compiled CNN with cross-entropy loss.

    References
    ----------
    Keras documentation: https://keras.io/api/
    """

    # First convolutional block: extract local features and reduce spatial dimensions
    model_layers = [
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, kernel_size, padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2))
    ]

    # Add a second convolutional block when requested
    # LLM (ChatGPT): Suggested using += to append a second convolutional block to the layer list 
    if conv_layers == 2:
        model_layers += [
            layers.Conv2D(64, kernel_size, padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2))
        ]

    # Flatten feature maps and produce one score (logit) for each of the 10 classes
    model_layers += [
        layers.Flatten(),
        layers.Dense(dense_units, activation="relu"),
        layers.Dropout(dropout),
        layers.Dense(10)
    ]

    model = keras.Sequential(model_layers)

    # from_logits=True because the final layer does not apply softmax
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"]
    )

    return model



def run_cv(Xtr, ytr, lr=1e-3, dropout=0.5, kernel_size=3,
           conv_layers=2, dense_units=1024, epochs=30):
    """
    Perform stratified 5-fold cross-validation for the CNN, using
    early stopping based on the mean validation loss across folds.

    Parameters
    ----------
    Xtr : ndarray, shape (n_samples, 28, 28)
        Training images.
    ytr : ndarray, shape (n_samples,)
        Integer class labels (0-9).
    lr : float
        Learning rate for the Adam optimizer.
    dropout : float
        Dropout rate applied after the dense hidden layer.
    kernel_size : int
        Size of the convolutional kernels.
    conv_layers : int
        Number of convolutional layers (1 or 2).
    dense_units : int
        Number of neurons in the dense hidden layer.
    epochs : int
        Maximum number of training epochs.

    Returns
    -------
    best_loss : float
        Lowest mean validation loss across the five folds.
    best_epoch : int
        Epoch at which the lowest mean validation loss was achieved.

    LLM-assisted
    ------------
    Tool: OpenAI ChatGPT.
    Role: Suggested code implementations and loop structures based
        on the authors' design of the cross-validation procedure.
    Modifications: The authors designed the overall procedure,
        wrote parts of the code, and specified how folds, training,
        validation loss, and early stopping should be handled.
        Selected LLM suggestions were reviewed, adapted, and
        integrated into the final implementation.
    """

    print(f"\nLR={lr}, Dropout={dropout}, Kernel={kernel_size}, "
          f"Conv layers={conv_layers}, Dense units={dense_units}")

    # Use the same reproducible stratified folds for all hyperparameter combinations
    cv = StratifiedKFold(5, shuffle=True, random_state=2026)
    folds = []

    for train_idx, val_idx in cv.split(Xtr, ytr):
        X_train, X_val = Xtr[train_idx], Xtr[val_idx]
        y_train, y_val = ytr[train_idx], ytr[val_idx]

        # Use training-fold statistics only to prevent validation data leakage
        mean, std = X_train.mean(), X_train.std()
        X_train = ((X_train - mean) / std).astype("float32")[..., None] # Convert to float32, the default floating-point dtype in Keras.
        X_val = ((X_val - mean) / std).astype("float32")[..., None] 

        # Initialize a separate CNN for each fold using a fixed random seed
        keras.utils.set_random_seed(2026)
        model = make_model(lr, dropout, kernel_size, conv_layers, dense_units)
        folds.append((model, X_train, y_train, X_val, y_val))

    best_loss, best_epoch, patience = np.inf, 0, 0

    # Train each fold model for one epoch before comparing mean validation loss
    for epoch in range(1, epochs + 1):
        losses = []

        for model, X_train, y_train, X_val, y_val in folds:
            history = model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=1,
                batch_size=64,
                verbose=0
            )
            losses.append(history.history["val_loss"][0])

        mean_loss = np.mean(losses)
        print(f"Epoch {epoch}: mean val loss = {mean_loss:.4f}")

        if mean_loss < best_loss:
            best_loss, best_epoch, patience = mean_loss, epoch, 0
        else:
            patience += 1

        # Stop after three consecutive epochs without improvement
        if patience >= 3:
            break

    print(f"Stopped at epoch {epoch}, best epoch: {best_epoch}")
    assert epoch == epochs or epoch == best_epoch + 3

    return best_loss, best_epoch