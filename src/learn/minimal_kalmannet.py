"""
================================================================================
 MINIMAL KalmanNet  --  a learning skeleton (single-GRU, 2x2 linear model)
================================================================================

GOAL
----
Grasp, by coding, the two things you said you don't yet know:
  (A) how a GRU/RNN is wired INTO the EKF/KF recursion to *replace* the analytic
      Kalman Gain, and
  (B) how that recurrent filter is *trained* end-to-end (BPTT) on state MSE.

We use the simplest system in the repo: a 2x2 *linear* canonical model.
Because it is linear, the classic Kalman Filter is OPTIMAL here -- so the classic
KF gives you a target to beat/match, which makes "is my network learning?"
unambiguous.

WHAT IS GIVEN vs WHAT YOU WRITE
-------------------------------
GIVEN (read it, don't change yet):
  * the linear system (F, H, Q, R) and a data generator
  * a classic Kalman Filter baseline (you already know this -- it's your ruler)
  * the filter recursion scaffolding (predict / update) and the train/eval loops'
    bookkeeping

YOU WRITE (search for the string  >>> TODO):
  TODO-1  build the gain network: input-FC -> GRU -> output-FC
  TODO-2  compute the 4 KalmanNet input features
  TODO-3  the forward flow: features -> FC -> GRU -> FC -> reshape to Kalman Gain
  TODO-4  the KF update step using the *learned* gain
  TODO-5  the BPTT training step: rollout, loss, backward, optimizer step

Each TODO has a "WHY THIS TEACHES" note. Do them in order. Run after each with:
    python learn/minimal_kalmannet.py
It will tell you which TODO is still unimplemented.

NOTE ON SHAPES (keep these on a sticky note):
  m = state dim = 2,  n = obs dim = 2,  B = batch size,  T = sequence length
  state x  : [B, m, 1]      observation y : [B, n, 1]
  GRU wants input shaped [seq_len=1, B, feature_dim]; we run 1 step at a time.
================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as func

torch.manual_seed(0)
device = torch.device("cpu")  # this example is tiny; CPU is fine

# ============================================================================
# 1. THE SYSTEM  (GIVEN)  --  2x2 linear canonical model
#      x_{t} = F x_{t-1} + w,   w ~ N(0, Q)
#      y_{t} = H x_{t}   + v,   v ~ N(0, R)
# ============================================================================
m, n = 2, 2

F = torch.eye(m)
F[0] = torch.ones(1, m)          # canonical form: top row of ones
H = torch.eye(n)                 # observe the state directly

r2 = 1.0                         # observation noise variance
v_dB = -20                       # process-to-obs noise ratio (dB), as in the repo
q2 = (10 ** (v_dB / 10)) * r2    # process noise variance  (q2 << r2 here)
Q = q2 * torch.eye(m)
R = r2 * torch.eye(n)

m1_0 = torch.zeros(m, 1)         # initial state mean


def f(x):
    """State evolution x -> F x.  x:[B,m,1] -> [B,m,1]"""
    return torch.bmm(F.expand(x.shape[0], m, m), x)


def h(x):
    """Observation x -> H x.  x:[B,m,1] -> [B,n,1]"""
    return torch.bmm(H.expand(x.shape[0], n, n), x)


def generate_data(N, T):
    """Generate N trajectories of length T. Returns (obs, target) both [N, dim, T]."""
    chol_Q = torch.linalg.cholesky(Q)
    chol_R = torch.linalg.cholesky(R)
    X = torch.zeros(N, m, T)
    Y = torch.zeros(N, n, T)
    x = m1_0.expand(N, m, 1).clone()
    for t in range(T):
        w = chol_Q @ torch.randn(N, m, 1)
        x = f(x) + w
        vobs = chol_R @ torch.randn(N, n, 1)
        y = h(x) + vobs
        X[:, :, t] = x.squeeze(2)
        Y[:, :, t] = y.squeeze(2)
    return Y, X


# ============================================================================
# 2. CLASSIC KALMAN FILTER  (GIVEN)  --  your optimal baseline / ruler
# ============================================================================
def classic_kf(Y):
    """Run the optimal KF on a batch of observations Y:[B,n,T] -> x_hat:[B,m,T]."""
    B, _, T = Y.shape
    x = m1_0.expand(B, m, 1).clone()
    P = torch.zeros(B, m, m)                      # start certain (matches NN init)
    Fb, Hb = F.expand(B, m, m), H.expand(B, n, n)
    Qb, Rb = Q.expand(B, m, m), R.expand(B, n, n)
    out = torch.zeros(B, m, T)
    for t in range(T):
        # predict
        x = torch.bmm(Fb, x)
        P = Fb @ P @ Fb.transpose(1, 2) + Qb
        # update
        S = Hb @ P @ Hb.transpose(1, 2) + Rb
        K = P @ Hb.transpose(1, 2) @ torch.linalg.inv(S)   # the analytic Kalman gain
        innov = Y[:, :, t:t + 1] - torch.bmm(Hb, x)
        x = x + torch.bmm(K, innov)
        P = P - K @ Hb @ P
        out[:, :, t] = x.squeeze(2)
    return out


# ============================================================================
# 3. MINIMAL KALMANNET  (YOU IMPLEMENT THE MARKED PARTS)
# ============================================================================
class MinimalKalmanNet(nn.Module):
    """
    Single-GRU KalmanNet for the 2x2 linear model.

    Big picture: identical recursion to the classic KF, EXCEPT the line that
    computes the Kalman Gain K. The classic KF computes K from P, H, R (which
    requires knowing Q, R). KalmanNet instead *learns* K_t from a few easily
    measured features, with a GRU carrying the (implicit) uncertainty state
    across time -- the GRU hidden state plays the role that P played in the KF.
    """

    def __init__(self, hidden_dim=30, in_mult=4, out_mult=4):
        super().__init__()
        self.m, self.n = m, n
        self.hidden_dim = hidden_dim

        # ------------------------------------------------------------------
        # >>> TODO-1 : build the gain network
        #
        # WHY THIS TEACHES: this is the literal substitution of "learned" for
        # "analytic". You will see the GRU is just nn.GRU(input_size, hidden);
        # nothing mystical. The FC layers adapt feature-dim -> GRU-dim -> gain.
        #
        # The 4 features we will feed (see TODO-2) have a combined dimension of:
        #     feat_dim = 2*self.n + 2*self.m          # = 8 for the 2x2 model
        # Build THREE submodules and assign them to self.*:
        #
        #   self.in_fc  : Linear(feat_dim -> feat_dim*in_mult) then ReLU
        #                 (a Sequential is convenient)
        #   self.gru    : nn.GRU(input_size = feat_dim*in_mult,
        #                        hidden_size = hidden_dim)
        #   self.out_fc : maps GRU output (hidden_dim) -> m*n, e.g.
        #                 Linear(hidden_dim -> hidden_dim*out_mult), ReLU,
        #                 Linear(hidden_dim*out_mult -> m*n)
        #
        # Replace the line below with your three submodules.
        # ------------------------------------------------------------------
        #raise NotImplementedError("Implement TODO-1: build in_fc, gru, out_fc")
        in_feat_dim = 2*self.n + 2*self.m
        self.in_fc = nn.Sequential(nn.Linear(in_feat_dim, in_feat_dim*in_mult), nn.ReLU())    
        self.gru = nn.GRU(in_feat_dim*in_mult, hidden_dim)
        self.out_fc = nn.Sequential(nn.Linear(hidden_dim, hidden_dim*out_mult),
                                     nn.ReLU(), nn.Linear(hidden_dim*out_mult, m*n))

    # ---- filter state bookkeeping (GIVEN) ---------------------------------
    def init_sequence(self, batch_size):
        """Reset filter + GRU hidden state at the start of each sequence."""
        self.batch_size = batch_size
        # posterior at t=0 (we start from the prior mean, certain)
        self.x_post = m1_0.expand(batch_size, m, 1).clone().to(device)
        self.x_post_prev = self.x_post.clone()      # x_hat_{t-1|t-1}
        self.x_prior_prev = self.x_post.clone()     # x_hat_{t-1|t-2}
        self.y_prev = h(self.x_post)                # y_{t-1}
        # GRU hidden state: shape [num_layers=1, batch, hidden_dim], start at 0
        self.hidden = torch.zeros(1, batch_size, self.hidden_dim, device=device)

    # ---- predict step (GIVEN -- identical to classic KF predict of the mean)
    def step_prior(self):
        self.x_prior = f(self.x_post)               # x_hat_{t|t-1} = F x_hat_{t-1|t-1}
        self.y_pred = h(self.x_prior)               # y_hat_{t|t-1} = H x_hat_{t|t-1}

    # ---- features (YOU IMPLEMENT) -----------------------------------------
    def compute_features(self, y):
        """
        >>> TODO-2 : compute the 4 KalmanNet input features and return them as a
        single tensor of shape [batch, 2*n + 2*m].

        WHY THIS TEACHES: these features are the network's "senses". They encode
        the same information the KF uses (innovations + how much the estimate is
        moving) but WITHOUT needing Q or R. Understanding them demystifies why a
        network can replace the gain.

        Compute (each squeezed to [batch, dim]):
          f1 = observation difference     : y - self.y_prev              (dim n)
          f2 = innovation difference      : y - self.y_pred              (dim n)
          f3 = forward evolution diff     : x_post - x_post_prev         (dim m)
          f4 = forward update difference  : x_post - x_prior_prev        (dim m)
        Normalize EACH with func.normalize(.., p=2, dim=1) (matches the paper),
        then torch.cat them along dim=1 and return.

        Hint: torch.squeeze(tensor, 2) turns [B,d,1] into [B,d].
        """
        #raise NotImplementedError("Implement TODO-2: compute & concat 4 features")
        f1 = y - self.y_prev
        f1_norm = func.normalize(f1, p=2, dim=1)
        f2 = y -self.y_pred
        f2_norm = func.normalize(f2, p=2, dim=1)
        f3 = self.x_post - self.x_post_prev
        f3_norm = func.normalize(f3, p=2, dim=1)
        f4 = self.x_post - self.x_prior_prev
        f4_norm = func.normalize(f4, p=2, dim=1)

        f_cat = torch.cat([f1_norm, f2_norm, f3_norm, f4_norm], dim=1)
        f_in = torch.squeeze(f_cat, 2)

        return f_in

    # ---- the learned gain: the forward flow (YOU IMPLEMENT) ---------------
    def compute_gain(self, features):
        """
        >>> TODO-3 : run features through in_fc -> GRU -> out_fc and reshape to a
        Kalman Gain matrix of shape [batch, m, n]. Store it in self.K_gain.

        WHY THIS TEACHES: this is the heart of "RNN inside the filter". You will
        see exactly how the GRU hidden state is threaded across time steps
        (self.hidden in, self.hidden out) -- that persistence is the learned
        analogue of propagating the covariance P.

        Steps:
          1. x = self.in_fc(features)                      # [B, feat*in_mult]
          2. GRU needs shape [seq_len=1, B, feat_dim]:
                 x = x.unsqueeze(0)
          3. out, self.hidden = self.gru(x, self.hidden)   # carry hidden forward!
          4. gain = self.out_fc(out.squeeze(0))            # [B, m*n]
          5. self.K_gain = gain.reshape(self.batch_size, m, n)
        """
        #raise NotImplementedError("Implement TODO-3: forward flow -> self.K_gain")
        x = self.in_fc(features)
        x = x.unsqueeze(0)
        out, self.hidden = self.gru(x, self.hidden)
        gain = self.out_fc(out.squeeze(0))
        self.K_gain = gain.reshape(self.batch_size, m, n)


    # ---- update step (YOU IMPLEMENT the gain application) -----------------
    def step_update(self, y):
        """
        >>> TODO-4 : apply the learned gain to correct the prior (KF update).

        WHY THIS TEACHES: shows the learned K plugs into the SAME update equation
        you know:  x_post = x_prior + K (y - y_pred).

        Do:
          innov   = y - self.y_pred                        # [B, n, 1]
          # update the bookkeeping the features depend on (order matters!):
          self.x_post_prev  = self.x_post                  # save old posterior
          self.x_prior_prev = self.x_prior                 # save this prior
          self.x_post = self.x_prior + torch.bmm(self.K_gain, innov)
          self.y_prev = y
        Return self.x_post.
        """
        #raise NotImplementedError("Implement TODO-4: KF update with learned gain")
        innov = y - self.y_pred
        self.x_post_prev = self.x_post
        self.x_prior_prev = self.x_prior
        self.x_post = self.x_prior + torch.bmm(self.K_gain, innov)
        self.y_prev = y
        return self.x_post


    # ---- one full KalmanNet step (GIVEN -- ties the pieces together) ------
    def forward(self, y):
        self.step_prior()                 # predict mean (given)
        feats = self.compute_features(y)  # TODO-2
        self.compute_gain(feats)          # TODO-3 -> sets self.K_gain
        return self.step_update(y)        # TODO-4 -> returns x_post


# ============================================================================
# 4. TRAINING (YOU IMPLEMENT THE CORE STEP) + EVAL
# ============================================================================
def mse_dB(pred, target):
    return 10 * torch.log10(torch.mean((pred - target) ** 2))


def train(model, Y_tr, X_tr, Y_cv, X_cv, n_steps=2000, batch=20, lr=1e-3, wd=1e-4):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    N, _, T = Y_tr.shape

    for step in range(n_steps):
        model.train()
        # ------------------------------------------------------------------
        # >>> TODO-5 : one BPTT training step.
        #
        # WHY THIS TEACHES: this is THE training mechanic. Unrolling the filter
        # over T steps builds one long computation graph; .backward() sends
        # gradients THROUGH every gain estimate and every GRU hidden update
        # (backprop-through-time). That is what makes the GRU learn to be a gain.
        #
        # Implement:
        #   1. opt.zero_grad()
        #   2. pick a random minibatch of `batch` indices from range(N)
        #         idx = torch.randint(0, N, (batch,))
        #   3. model.init_sequence(batch)          # reset filter + hidden state
        #   4. x_hat = torch.zeros(batch, m, T)
        #   5. roll the filter forward over time:
        #         for t in range(T):
        #             y_t = Y_tr[idx, :, t:t+1]                  # [batch, n, 1]
        #             x_hat[:, :, t] = model(y_t).squeeze(2)
        #   6. loss = MSELoss(x_hat, X_tr[idx])    # nn.MSELoss(reduction='mean')
        #   7. loss.backward()
        #   8. opt.step()
        #
        # Tip: define  loss_fn = nn.MSELoss()  once outside the loop if you like.
        # Replace the next line with your implementation.
        # ------------------------------------------------------------------
        #raise NotImplementedError("Implement TODO-5: the BPTT training step")
        opt.zero_grad() # initialize gradient to zero
        idx = torch.randint(0, N, (batch, ))
        model.init_sequence(batch)
        x_hat = torch.zeros(batch, m, T)
        MSELoss = nn.MSELoss(reduction='mean')
        for t in range(T):
            y_t = Y_tr[idx,:,t:t+1]
            x_hat[:,:,t] = model(y_t).squeeze(2)
        
        loss = MSELoss(x_hat, X_tr[idx])
        loss.backward()
        opt.step()

        if step % 100 == 0:
            model.eval()
            with torch.no_grad():
                model.init_sequence(Y_cv.shape[0])
                x_cv = torch.zeros(Y_cv.shape[0], m, T)
                for t in range(T):
                    x_cv[:, :, t] = model(Y_cv[:, :, t:t + 1]).squeeze(2)
                cv_loss = mse_dB(x_cv, X_cv)
                print(f"step {step:4d} | train {mse_dB(x_hat, X_tr[idx]):6.2f} dB"
                      f" | cv {cv_loss:6.2f} dB")
                # save whenever cv improves (best-model checkpointing)
                if not hasattr(model, '_best_cv') or cv_loss < model._best_cv:
                    model._best_cv = cv_loss
                    torch.save(model.state_dict(), 'learn/knet_best.pt')


def main():
    T = 100
    print("Generating data ...")
    Y_tr, X_tr = generate_data(N=1000, T=T)
    Y_cv, X_cv = generate_data(N=100, T=T)
    Y_te, X_te = generate_data(N=200, T=T)

    # Baselines: how good is "just trust the noisy observation", and the optimal KF
    print(f"Observation noise floor : {mse_dB(Y_te, X_te):6.2f} dB")
    print(f"Classic (optimal) KF    : {mse_dB(classic_kf(Y_te), X_te):6.2f} dB")
    print("  ^ your KalmanNet should approach the KF line.\n")

    model = MinimalKalmanNet().to(device)
    print("Trainable params:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    train(model, Y_tr, X_tr, Y_cv, X_cv)

    model.eval()
    with torch.no_grad():
        model.init_sequence(Y_te.shape[0])
        x_te = torch.zeros(Y_te.shape[0], m, T)
        for t in range(T):
            x_te[:, :, t] = model(Y_te[:, :, t:t + 1]).squeeze(2)
    print(f"\nKalmanNet test          : {mse_dB(x_te, X_te):6.2f} dB")


if __name__ == "__main__":
    main()
