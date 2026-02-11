
import numpy as np
from methods import data_generation, X_update, N_counts
import matplotlib.pyplot as plt

def gibbs_(K, X, Y, a0, b0, q0, t0, p_bar, x0=1):

    # initialization of priors
    alpha = np.random.beta(a0, b0)
    beta  = np.random.beta(q0, t0)
    p     = np.random.uniform(0, p_bar)

    alpha_pos = [alpha]
    beta_pos  = [beta]
    p_pos     = [p]

    n = len(X)
    props = np.zeros(K)

    for j in range(K):
        X = X_update(Y, X, alpha, beta, p, x0=x0)
        # in this trace what's the proportion the comm system was active?
        props[j] = np.sum(X == 1)/n

        # transition counts from updated X
        N10 = N_counts(X, 1, 0)
        N01 = N_counts(X, 0, 1)
        N00 = N_counts(X, 0, 0)
        N11 = N_counts(X, 1, 1)

        M = int(np.sum(Y != X)) # mismatches between X and Y

        # update alpha, beta
        alpha = np.random.beta(N01 + a0, N00 + b0)
        beta  = np.random.beta(N10 + q0, N11 + t0)

        # update p only with a Beta with support [0, p_bar]
        while True:
            p_try = np.random.beta(M + 1, n - M + 1)
            if p_try <= p_bar:
                p = p_try
                break

        alpha_pos.append(alpha)
        beta_pos.append(beta)
        p_pos.append(p)
        prop_active = np.mean( props )

    return np.array(alpha_pos), np.array(beta_pos), np.array(p_pos), prop_active


if __name__ == "__main__":
    # ---------------------------------------------------------------------------------------
    # Data generation!
    # ---------------------------------------------------------------------------------------
    X0 = 1 # initial state of the X trace
    n = 100 # length of the trace X and Y (how much we observe from the problem)
    alpha_true = 0.2 # prob of going from 0 to 1
    beta_true  = 0.8 # prob of going from 1 to 0
    p_true = 0.20

    Y = data_generation(p_true, X0, n, alpha_true, beta_true)



    t = np.arange(len(Y))
    plt.figure(figsize=(10, 4))
    # --- Left: dot plot ---
    plt.subplot(1, 2, 1)
    plt.scatter(t, Y, s=20)
    plt.yticks([0, 1])
    plt.xlabel("time index")
    plt.ylabel("Y")
    plt.title("Observed data (dot plot)")
    # --- Right: histogram with separated bars ---
    plt.subplot(1, 2, 2)
    plt.hist(Y, bins=[-0.5, 0.5, 1.5], rwidth=0.6)
    plt.xticks([0, 1])
    plt.xlabel("Y value")
    plt.ylabel("count")
    plt.title("Histogram of Y")
    # ---------------------
    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------------------------------------
    # SIMULATION
    # ---------------------------------------------------------------------------------------
    K = 10000 # number of simulations
    # prior parameters
    a0 = 1 #0.12 #1
    b0 = 1 #0.48 #1
    q0 = 1 #0.48 #1
    t0 = 1 #0.12 #1
    # this basically means we set uniforms(0,1) for the alpha and beta parameters
    # non-informative priors to see how much can the model thin and find the true parameters.
    p_bar = 0.24
    X_init = Y.copy()   # starting trace of X is X=Y.

    alpha_pos, beta_pos, p_pos, prop_active = gibbs_(K, X_init, Y, a0, b0, q0, t0, p_bar)

    # print(alpha_pos[-5:])
    # print(beta_pos[-5:])
    # print(p_pos[-5:])
    print(prop_active)  # long-run proportion of time active

    # ---------------------------------------------------------------------------------------
    # checking convergence of the chains!
    # ---------------------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
    # alpha
    axes[0].plot(alpha_pos)
    axes[0].set_title(r"$\alpha$")
    axes[0].set_ylabel("value")
    axes[0].set_xlabel("iteration")
    # beta
    axes[1].plot(beta_pos)
    axes[1].set_title(r"$\beta$")
    axes[1].set_xlabel("iteration")
    # p
    axes[2].plot(p_pos)
    axes[2].set_title(r"$p$")
    axes[2].set_xlabel("iteration")
    # ---------------- 
    plt.tight_layout()
    plt.savefig("trace_plots.pdf")
    plt.show()

    # ---------------------------------------------------------------------------------------
    # Pointwise estimators
    # ---------------------------------------------------------------------------------------
    # medians since we deal with empirical distributions
    alpha_med = np.median(alpha_pos)
    beta_med  = np.median(beta_pos)
    p_med     = np.median(p_pos)

    # ---------------------------------------------------------------------------------------
    # 95% Credible Intervals (2.5% and 97.5%)
    # ---------------------------------------------------------------------------------------
    alpha_ci = np.quantile(alpha_pos, [0.025, 0.975])
    beta_ci  = np.quantile(beta_pos,  [0.025, 0.975])
    p_ci     = np.quantile(p_pos,     [0.025, 0.975])

    print("alpha median:", alpha_med, "95% CI:", alpha_ci)
    print("beta  median:", beta_med,  "95% CI:", beta_ci)
    print("p     median:", p_med,     "95% CI:", p_ci)