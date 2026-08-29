import numpy as np
import scipy.linalg as sla
from scipy.special import softmax 
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

def calc_local_opt(X_H, y_H, H, pi, dp, reg_param):
    lr_args = dict(
        solver='lbfgs',
        l1_ratio=0,
        C=1/reg_param,
        fit_intercept=False, 
        max_iter=1000,
    )
    
    pi_sample_weights = []
    unif_sample_weights = []
    for node_idx, pi_i in zip(H, pi):
        idx = dp[node_idx]
        pi_sample_weights.extend([pi_i / len(idx)] * len(idx))
        unif_sample_weights.extend([(1/len(H)) / len(idx)] * len(idx))
    
    clf = LogisticRegression(**lr_args)
    clf.fit(X_H, y_H, sample_weight=unif_sample_weights)
    clf_pi = LogisticRegression(**lr_args)
    clf_pi.fit(X_H, y_H, sample_weight=pi_sample_weights)

    l2_penalty = lambda x: 0.5 * reg_param * np.linalg.norm(x)**2

    return {
        'x_star': clf.coef_.T,
        'x_pi_star': clf_pi.coef_.T,
        'F_star': log_loss(y_H, clf.predict_proba(X_H)) + l2_penalty(clf.coef_),
        'F_pi_star': log_loss(y_H, clf_pi.predict_proba(X_H)) + l2_penalty(clf_pi.coef_),
    }

def effective_mixing(W, H, gamma_vec, pi_t):
    Wh = W[np.ix_(H, H)]
    g = np.asarray(gamma_vec)[H] 

    Wbar = (1.0 - g)[:, None] * Wh
    np.fill_diagonal(Wbar, 0.0)
    np.fill_diagonal(Wbar, 1.0 - Wbar.sum(1))

    pi = np.asarray(pi_t, float)[H] / (1.0 - g)
    pi /= pi.sum()

    return Wbar, pi 

class MetricsCalculator():
    def __init__(self, config, global_dataset, rng):
        self.X_train = global_dataset['X_train']
        self.y_train = global_dataset['y_train']
        self.X_test = global_dataset['X_test']
        self.y_test = global_dataset['y_test']
        self.C = global_dataset['num_classes']

        self.reg_param = config['reg_param']
        self.alpha_init = config['alpha_init']
        self.rng = rng

    def __call__(self, sim_params, models, gamma_vec, beta_C, proj_const, pi_t):
        self.W, self.H, self.B, _, self.pi = sim_params
        dB_pi = float(sum(self.pi[k] * self.W[i, self.B].sum() for k, i in enumerate(self.H))) if len(self.B) else 0.0
        return dict(dB_pi=dB_pi)
