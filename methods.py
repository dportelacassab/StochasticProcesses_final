import numpy as np

def data_generation(p, X0, n, alpha, beta):
    X = np.zeros(n+1)
    Y = np.zeros(n)

    X[0] = X0
    for i in range(n):
        In = np.random.binomial(1, p)
        Y[i] = X[i]*(1 - In) + (1 - X[i])*In

        if X[i] == 0: X[i+1] = np.random.binomial(1, alpha)
        else: X[i+1] = np.random.binomial(1, 1 - beta)
    return Y  # numpy array


def checker(x_curr, x_prev, x_next, y, p, alpha, beta, last=False):
    # ----------   P(Yi | Xi = x_curr, p)             ----------
    if y == x_curr: p1 = 1 - p
    else:          p1 = p
    # ----------   P(Xi = x_curr | Xi-1, alpha, beta) ----------
    if x_prev == 0:
        if x_curr == 0: p2 = 1 - alpha
        else:           p2 = alpha
    else:  # x_prev == 1
        if x_curr == 0: p2 = beta
        else:           p2 = 1 - beta

    w = p1 * p2

    # ----------   P(Xi+1 | Xi = x_curr, alpha, beta) ----------
    if not last:
        if x_curr == 0:
            if x_next == 0: p3 = 1 - alpha
            else:           p3 = alpha
        else:  # x_curr == 1
            if x_next == 0: p3 = beta
            else:           p3 = 1 - beta
        w *= p3
    return w


def X_update(Y, X, alpha, beta, p, x0=1):
    n = len(X)
    X_up = X.copy()

    # i = 0,...,n-2 (three factors)
    for i in range(n-1):
        x_prev = x0 if i == 0 else X_up[i-1]
        x_next = X_up[i+1]
        y = Y[i]

        w0 = checker(0, x_prev, x_next, y, p, alpha, beta, last=False)
        w1 = checker(1, x_prev, x_next, y, p, alpha, beta, last=False)

        denom = w0 + w1
        q_i = 0.5 if denom == 0 else (w1 / denom)  # prob Xi=1

        X_up[i] = np.random.binomial(1, q_i)

    # i = n-1 (two factors only) the last position!
    i = n - 1
    x_prev = x0 if i == 0 else X_up[i-1]
    y = Y[i]

    w0 = checker(0, x_prev, 0, y, p, alpha, beta, last=True)
    w1 = checker(1, x_prev, 0, y, p, alpha, beta, last=True)

    denom = w0 + w1
    q_i = 0.5 if denom == 0 else (w1 / denom)

    X_up[i] = np.random.binomial(1, q_i)
    return X_up


def N_counts(X, prev, curr):
    tot = 0
    for i in range(1, len(X)):
        if X[i-1] == prev and X[i] == curr: tot += 1
    return tot