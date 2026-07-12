# A Tour of Dynamic Filtering: From Classical Kalman Filter to Data-Driven KalmanNet
---

## Classical Kalman Filter

### Aim
* **Filtering:** Recovering internal state of a system from noisy measurements. 
### Assumptions
* **Known and Linear Dynamics:** The system dynamics is assumed to be known and linear.

$$
\begin{aligned}
  x_{k+1} &= F \cdot x_k + q_k \\
  \text{where} \quad q_k &\sim \mathcal{N}(0, Q)
\end{aligned}
$$


* **Known and Linear Measurement model:** The observation model is assumed to be completely known and linear.

$$
\begin{aligned}
z_k &= H \cdot x_k + r_k \\
\text{where} \quad r_k &\sim \mathcal{N}(0, R)
\end{aligned}
$$

* **White Noise:** The motion and measurement noise are uncorrelated with each other and among themselves.
  $$
  \begin{aligned}
    \mathbb{E}[q_k \cdot r_j^T ] &= 0 \quad \forall \ k, j
  \end{aligned}
  $$

  $$
  \begin{aligned}
    \mathbb{E}[q_k \cdot q^T_{k+1}] &= 0 \\
    \mathbb{E}[r_k \cdot r^T_{k+1}] &=  0
  \end{aligned}
  $$

* **Gaussian Statistics:** The noise statistics follows a Gaussian distribution.

* **Initial State Distribution:**
$$x_0 \sim \mathcal{N}(\mu_0, P_0)$$

### Filtering Solution Formulation

* The beauty of Kalman Filter lies in its online sequential estimation and mathematical elegance. The mathematical formulation can be described into three steps. The idea is not to delve into the gory mathematical details but touch upon the essence.

#### Prediction Step: Model Based Estimation

* The prediction step is based completely on the motion model. The current state i.e. $k^{th}$ is estimated from the previous state estimate i.e. $k-1^{th}$.

$$
\begin{aligned}
\hat{x}^-_{k} &= F \cdot \hat{x}_{k-1} \\
P^-_{k} &= FP_{k-1}F^T + Q
\end{aligned}
$$
* The minus ($-$) sign indicates that the estimate is the result of the *prediction step*. 

#### Mapping: From State Space to Measurement Space

* Predicted likelihood and predicted measurement covariance in measurement space
$$
\begin{aligned}
\hat{z}_k &= H \cdot \hat{x}^-_{k} \\
  S_k &= H P^-_{k} H^T + R
\end{aligned}
$$

#### Update: Measurement Assimilation 


$$
\begin{aligned}
\hat{x}_k &=  x^-_k + K(z_k - \hat{z}_k) \\
P_k &= P^-_k - KHP^-_k
\end{aligned}
$$
* $K$ is the Kalman Gain. Intuitively, it can be thought as the ratio of confidence in the predicted state uncertainity and measurement uncertiainity.
  $$
  \begin{aligned}
  K = P^-_k H^TS^{-1}_k
  \end{aligned}
  $$

 ### Mathematical Intuition
* *Kalman Gain* is fundamentally a regression coefficient,
$$K = \frac{\text{Cov}(x,z)}{\text{Var}(z)} = P_{xz}S_k^{-1},$$ exactly analogous to the slope in linear regression $$\beta = \frac{\text{Cov}(X,Y)}{\text{Var}(Y)}.$$
* It is the single most important term in all of kalman filter. Perhaps, the idea that it can be learned comes from the fact that it is indeed a regression coefficient in linear regression that can be obtained from the data.

## Extended Kalman Filter (EKF)
* The EKF is the most natural extension of Classical Kalman filter, developed soon after the Classical Kalman filter by R. Kalman in $1962$. It is based on the first order Taylor's series approximation for a non-linear motion model.

* For a non-linear motion model $x_{k+1} = f(x_k) + q_k$ and measurement model $z_k = h(x_k) + r_k$, the EKF linearizes about the current estimate using the Jacobians at their linearlization points $\hat{x}_{k-1}$ and $\hat{x}_k^-$ respectively.

$$
\begin{aligned}
  F_k &= \left. \frac{\partial f}{\partial x} \right|_{x = \hat{x}_{k-1}} \\
  H_k &= \left. \frac{\partial h}{\partial x} \right|_{x = \hat{x}^-_{k}}
\end{aligned}
$$

* The predicted equation takes the form: 
$$
\begin{aligned}
f(x) &= f(x) + F_k \delta x + \frac{1}{2} \delta x ^T \mathcal{H}\delta x + \cdots \\
f(x) &\approx f(\hat{x}_{k-1}) + F_k(x - \hat{x}_{k-1})
\end{aligned}
$$

| Quantity | Uses what? |
|---|---|
| **State prediction** $\hat{x}^-_k = f(\hat{x}_{k-1})$ | the full nonlinear $f$ |
| **Covariance prediction** $P^-_k = F_k P_{k-1} F_k^T + Q$ | only the linearized Jacobian $F_k$ |

* The prediction covariance is only upto *first-order accurate*. The discarded second-order (Hessian) term is actually the curvature of $f$ &mdash; and that curvature is what corrupts the covariance.

### Two distinct errors are introduced
1. **The covariance is biased** &mdash; *Underestimated* near regions of high curvature.
2. **The mean is also biased** &mdash; EKF sets the predicted mean to
$$
\begin{aligned}
\hat{x}_k^- &= f(\hat{x}_{k-1}) = f(\mathbb{E}[x])\\
\mathbb{E}\left[f(x)\right] &\neq f\left(\mathbb{E}[x]\right) \text{when $f$ is nonlinear (Jensen's inequality)}
\end{aligned}
$$
