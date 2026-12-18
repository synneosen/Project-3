"""
FFNN
"""
# Reused from Project 2.

import numpy as np
from sklearn.model_selection import StratifiedKFold
from optimizers import Adam
from data import one_hot

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_der(z):
    s = sigmoid(z)
    return s * (1.0 - s)


def relu(z):
    return np.maximum(0.0, z)


def relu_der(z):
    return np.where(z > 0, 1.0, 0.0)


def leaky_relu(z, alpha=0.01):
    return np.where(z > 0, z, alpha * z)


def leaky_relu_der(z, alpha=0.01):
    return np.where(z > 0, 1.0, alpha)

def linear(z):
    return z


def linear_der(z):
    return np.ones_like(z)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_der),
    "relu": (relu, relu_der),
    "leaky_relu": (leaky_relu, leaky_relu_der),
    "identity": (linear, linear_der),
    "softmax": (softmax, None),
}


def mse(y_pred, y_true):
    n = y_true.shape[0]
    return np.sum((y_pred - y_true) ** 2) / n


def mse_der(y_pred, y_true):
    n = y_true.shape[0]
    return 2.0 * (y_pred - y_true) / n


def cross_entropy(y_pred, y_true, eps=1e-12):
    n = y_true.shape[0]
    return -np.sum(y_true * np.log(np.clip(y_pred, eps, 1.0))) / n

def binary_cross_entropy(y_pred, y_true, eps=1e-12):
    n = y_true.shape[0]
    probabilities = np.clip(y_pred, eps, 1.0 - eps)
    return -np.sum(
        y_true * np.log(probabilities)
        + (1.0 - y_true) * np.log(1.0 - probabilities)
    ) / n


COSTS = {
    "mse": (mse, mse_der),
    "cross_entropy": (cross_entropy, None),
    "binary_cross_entropy": (binary_cross_entropy, None),
}

# FFNN network:
class NeuralNetwork:
    def __init__(self, layer_sizes, activations, cost="mse", l1=0.0, l2=0.0, seed=2026):
        self.layer_sizes = layer_sizes
        self.activations = activations
        self.cost_name = cost
        self.l1 = l1
        self.l2 = l2
        

        np.random.seed(seed)
        self.params = [] #the list in which the initial W, b parameters will be stored as tuples for each layer

        for i in range(len(layer_sizes) - 1):
            #shape of W and b determined by input and output size of the layer
            n_in = layer_sizes[i]
            n_out = layer_sizes[i + 1]

            #He for ReLU family, Xavier for other activations
            if activations[i] == "relu" or activations[i] == "leaky_relu":
                scale = np.sqrt(2 / n_in)
            else:
                scale = np.sqrt(1 / n_in)

            W = np.random.randn(n_in, n_out) * scale #the weights are picked randomly from scaled normal distribution
            b = np.zeros((1, n_out))  #bias starts at 0 and gets updated through training. 0 used because simple, reliable choice. 

            self.params.append((W, b))

    def forward(self, X):
        self.a = [X] #first a stored as the initial input 
        self.z = []

        a = X

        #loop through the layers and calculate z and then a. Append these to z and a to keep history for backward()
        for i in range(len(self.params)):
            W, b = self.params[i]

            z = a @ W + b
            a = ACTIVATIONS[self.activations[i]][0](z)

            self.z.append(z)
            self.a.append(a)

        return a #makes it simpler to retrieve the final output

    def backward(self, X, y):
        output = self.forward(X)
        n = X.shape[0] #number of input data points

        #derivative of the cost function dC/da
        #delta = COSTS[self.cost_name][1](output, y)

        #dC/da times derivative of the last activation function da/dz = derivative of the cost function w.r.t. z at the last activation
        #delta = delta * ACTIVATIONS[self.activations[-1]][1](self.z[-1])
        if self.cost_name == "cross_entropy" and self.activations[-1] == "softmax":
        # Derivert av gjennomsnittlig cross-entropy med hensyn på z
            delta = (output - y) / n
        else:
            # Samme beregning som før for regresjon med MSE
            delta = COSTS[self.cost_name][1](output, y)
            delta = delta * ACTIVATIONS[self.activations[-1]][1](self.z[-1])

        gradients = [] #list for storing gradient at each activation 

        #going backwards through the layers
        for i in reversed(range(len(self.params))):
            W, b = self.params[i]

            dW = self.a[i].T @ delta #dC/dW = dC/dz * dz/dW = delta * a(i-1) (which here has index a[i]). Since initial input is stored as a[0], layer[0] gets 
                                         #a[0] as input, meaning input a from previous layer (i-1) here gets indexed a[i].
            db = np.sum(delta, axis=0, keepdims=True) #dC/db = dC/dz * dz/db = delta

            #regularization
            dW += self.l1 * np.sign(W) #C_total = C + l1*sum(|W|) => (dC/dW)_total = dC/dW + l1*sign(W). Can push weights to zero.  
            dW += self.l2 * W #C_total = C + (l2/2)*sum(W^2) => (dC/dW)_total = dC/dW + l2*W. Penalizes large weights

            gradients.insert(0, (dW, db))

            #in next layer gradient is given by d
            if i > 0:
                delta = delta @ W.T #in next layer (i-1) we get dC/da(i-1) = delta * dz(i)/da(i-1) = delta * W(i)
                delta = delta * ACTIVATIONS[self.activations[i-1]][1](self.z[i-1]) #dC/dz(i-1) = delta * W(i) * da(i-1)/dz(i-1). 
                                                                                   #In next layer this is multiplied by dz(i-1)/dW(i-1) = a(i-2).

        return gradients

    def predict(self, X):
        """Regression: same as forward. Classification: class index per sample."""
        output = self.forward(X)

        if self.cost_name == "mse": #when we use MSE we need raw predictions
            return output 

        if output.shape[1] == 1: #if column vector, return 1D vector with 1 for values >= 0.5 and 0 for <0.5
            return (output >= 0.5).astype(int).flatten()

        return np.argmax(output, axis=1) #if we have more columns, return each row index with the highest score

    def cost(self, X, y):
        output = self.forward(X)
        data_loss = COSTS[self.cost_name][0](output, y)
        penalty = sum(
            self.l1 * np.sum(np.abs(W)) + 0.5 * self.l2 * np.sum(W**2)
            for W, _ in self.params
        )
        return data_loss + penalty


#Siden batch size = none trener vi på full batch...
def train(model, optimizer, X, y, epochs, batch_size=None, seed=2026, X_val=None, y_val=None):
    history = {"train": [], "val": []} #store cost per epoch
    n = X.shape[0] 
    rng = np.random.default_rng(seed)

    if batch_size is None:
        batch_size = n

    for epoch in range(epochs):

        #shuffle sample indices at the start of each epoch
        indices = rng.permutation(n)

        #shuffle X and y in the same order
        X_shuffled = X[indices]
        y_shuffled = y[indices]

        #split data into batches
        for start in range(0, n, batch_size):
            end = start + batch_size

            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            #calculate gradients using backpropagation
            gradients = model.backward(X_batch, y_batch)

            #optimizer returns updated weights and biases
            model.params = optimizer.step(model.params, gradients)

        #calculate training cost after the epoch
        train_cost = model.cost(X, y)
        history["train"].append(train_cost)

        #calculate validation cost if validation data is provided
        if X_val is not None and y_val is not None:
            val_cost = model.cost(X_val, y_val)
            history["val"].append(val_cost)

    return history

def train_classification(model, optimizer, X, y, epochs, batch_size=None, seed=2026, X_val=None, y_val=None):
    history = {"train": [], "val": []} #store cost per epoch
    n = X.shape[0] 
    rng = np.random.default_rng(seed)

    if batch_size is None:
        batch_size = n

    for epoch in range(epochs):

        #shuffle sample indices at the start of each epoch
        indices = rng.permutation(n)

        #shuffle X and y in the same order
        X_shuffled = X[indices]
        y_shuffled = y[indices]

        #split data into batches
        for start in range(0, n, batch_size):
            end = start + batch_size

            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            #calculate gradients using backpropagation
            gradients = model.backward(X_batch, y_batch)

            #optimizer returns updated weights and biases
            model.params = optimizer.step(model.params, gradients)

        #calculate training cost after the epoch
        #train_cost = model.cost(X, y)
        train_cost = cross_entropy(model.forward(X), y)
        history["train"].append(train_cost)

        #calculate validation cost if validation data is provided
        if X_val is not None and y_val is not None:
            #val_cost = model.cost(X_val, y_val)
            val_cost = cross_entropy(model.forward(X_val), y_val)
            history["val"].append(val_cost)

    return history



def run_cv_ffnn(Xtr, ytr, lr=1e-3, l1=0.0, l2=0.0,
                hidden_layers=2, nodes=50, activations="relu",
                epochs=30, batch_size=64):

    """
    Perform 5-fold stratified cross-validation for a feedforward neural network (FFNN).

    Each fold is standardized using its own training data. The model is trained
    until the maximum number of epochs is reached or the average validation loss
    across folds fails to improve for 3 consecutive epochs.

    Parameters
    ----------
    Xtr : ndarray
        Training images of shape (n_samples, 28, 28).
    ytr : ndarray
        Integer class labels (0-9).
    lr : float
        Learning rate for the Adam optimizer.
    l1, l2 : float
        L1 and L2 regularization strengths.
    hidden_layers : int
        Number of hidden layers.
    nodes : int or list
        Number of nodes per hidden layer.
    activations : str or list
        Activation function(s) for the hidden layers.
    epochs : int
        Maximum number of training epochs.
    batch_size : int
        Number of samples per training batch.

    Returns
    -------
    best_loss : float
        Lowest mean validation cross-entropy loss across the 5 folds.
    best_epoch : int
        Epoch at which the lowest mean validation loss was achieved.
    """

    # Allow different nodes and activations per hidden layer
    node_sizes = [nodes] * hidden_layers if isinstance(nodes, int) else list(nodes)
    acts = [activations] * hidden_layers if isinstance(activations, str) else list(activations)

    if len(node_sizes) != hidden_layers or len(acts) != hidden_layers:
        raise ValueError("nodes and activations must match hidden_layers")

    cv = StratifiedKFold(5, shuffle=True, random_state=2026)
    folds = []

    for train_idx, val_idx in cv.split(Xtr, ytr):
        X_train, X_val = Xtr[train_idx], Xtr[val_idx]
        y_tr, y_v = ytr[train_idx], ytr[val_idx]

        # Same fold-wise standardization as CNN
        mean, std = X_train.mean(), X_train.std()
        X_train = ((X_train - mean) / std).astype("float32").reshape(len(train_idx), -1)
        X_val = ((X_val - mean) / std).astype("float32").reshape(len(val_idx), -1)

        # One-hot encoding for cross-entropy
        y_train = one_hot(y_tr)
        y_val = one_hot(y_v)

        model = NeuralNetwork(
            [784] + node_sizes + [10],
            acts + ["softmax"],
            cost="cross_entropy",
            l1=l1, l2=l2, seed=2026
        )

        optimizer = Adam(learning_rate=lr)
        folds.append((model, optimizer, X_train, y_train, X_val, y_val))

    best_loss, best_epoch, patience = np.inf, 0, 0

    for epoch in range(1, epochs + 1):
        losses = []

        for model, optimizer, X_train, y_train, X_val, y_val in folds:
            history = train_classification(
                model, optimizer, X_train, y_train,
                epochs=1, batch_size=batch_size,
                seed=2026 + epoch, #Different shuffling of data inside each fold for every epoch. Folds still remain the same, so still fair comparison with other methods.
                X_val=X_val, y_val=y_val
            )
            losses.append(history["val"][0])

        mean_loss = np.mean(losses)
        print(f"Epoch {epoch}: mean val loss = {mean_loss:.4f}")

        if mean_loss < best_loss:
            best_loss, best_epoch, patience = mean_loss, epoch, 0
        else:
            patience += 1

        if patience >= 3:
            break

    print(f"Stopped at epoch {epoch}, best epoch: {best_epoch}")
    return best_loss, best_epoch