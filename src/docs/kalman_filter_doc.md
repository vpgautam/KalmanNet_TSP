# Classical Kalman Filter
## Aim
**Filtering:** Recovering internal state of a system from noisy measurements. 
## Assumptions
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

* **White Noise:** The process and measurement noise are uncorrelated with each other and among themselves.
  $$
  \begin{aligned}
    \mathbb{E}[q_k \cdot r_j^T ] &= 0 \quad \forall \ k, j
  \end{aligned}
  $$

  $$
  \begin{aligned}
    \mathbb{E}[q_k \cdot q_{k+1}] &= \mathbb{E}[q_k] \cdot \mathbb{E}{q_{k+1}} = 0 \\
    \mathbb{E}[r_k \cdot r_{k+1}] &= \mathbb{E}[r_k] \cdot \mathbb{E}[r_{k+1}] = 0
  \end{aligned}
  $$

* **Gaussian Statistics** The noise statistics follows a Gaussian distribution.

* 