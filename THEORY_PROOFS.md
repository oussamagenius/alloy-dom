# Formal Theory and Proofs — `AlloyDom` (`alloy-dom`)

> **Terminology Note (Updated 2026-12-26):** Results are calibrated honestly as **Theorems 1–3**, **Proposition 1**, and **Corollary 1**.

## Setup and Notation

Let $\mathcal{D} = \{(p_i^{(A)}, p_i^{(B)}, T_i, R_i)\}_{i=1}^n$ denote $n$ paired observations evaluated on two competing probabilistic predictors $p_i^{(A)}, p_i^{(B)} \in [0,1]$, where:
- $Y_i \in \{0,1\}$ is the **unobserved true binary outcome** (e.g., definitive histopathology),
- $T_i \in \mathcal{T} = \{1,\dots,T\}$ is the **observed reference-standard tier** (e.g., `histo`, `follow_up`, `confocal`, `consensus`, `swede_only`),
- $R_i \in \{0,1\}$ is the **observed binary label** produced by tier $T_i$.

Partition the sample indices into the $2T$ observed tier-label cells:
$$I_{t,0} = \{i : T_i = t,\; R_i = 0\}, \qquad I_{t,1} = \{i : T_i = t,\; R_i = 1\},$$
with cell counts $n_{t,0} = |I_{t,0}|$ and $n_{t,1} = |I_{t,1}|$.

For a strictly proper binary scoring rule $L : [0,1] \times \{0,1\} \to \mathbb{R}$, define the empirical paired loss difference:
$$\Delta_L(Y) = \frac{1}{n} \sum_{i=1}^n \Big( L(p_i^{(A)}, Y_i) - L(p_i^{(B)}, Y_i) \Big).$$
Under our sign convention, **$\Delta_L(Y) < 0$ means Model A beats Model B** (strictly lower loss).

For integer error budgets $u = \{(u_{t,0}, u_{t,1})\}_{t \in \mathcal{T}}$ with $0 \le u_{t,r} \le n_{t,r}$, define the **multi-tier alloyed-reference polytope** (its integer points):
$$\mathcal{Y}(u) = \left\{ Y \in \{0,1\}^n : \sum_{i \in I_{t,0}} Y_i \le u_{t,0} \;\text{ and }\; \sum_{i \in I_{t,1}} (1 - Y_i) \le u_{t,1}, \;\; \forall t \in \mathcal{T} \right\}.$$
Crucially, $\mathcal{Y}(u)$ imposes **no conditional independence assumption** between $(p^{(A)}, p^{(B)})$ and $R - Y$ given $(Y, T)$.

---

## Theorem 1 — Exact Savage Linearization, $O(n\log n)$ Fixed-Budget & Coupled $(\mathrm{Se}_t, \mathrm{Sp}_t)$ Bounds

**Statement.**
1. *(Affine Identity)* For any binary scoring rule $L(p, y)$ and any two predictions $p_A, p_B \in [0,1]$, the paired loss difference is **exactly affine** in $y \in \{0,1\}$:
   $$L(p_A, y) - L(p_B, y) = c_0(p_A, p_B) + w(p_A, p_B)\, y,$$
   where $c_0(p_A, p_B) = L(p_A, 0) - L(p_B, 0)$ and $w(p_A, p_B) = [L(p_A, 1) - L(p_B, 1)] - [L(p_A, 0) - L(p_B, 0)]$.

   Explicit forms for the five canonical scoring rules used in `alloy_dom`:
   - **Brier score** $L(p, y) = (p - y)^2$:
     $$c_0 = p_A^2 - p_B^2, \qquad w = 2(p_B - p_A).$$
   - **Log-Loss** (clipped to $[\varepsilon, 1-\varepsilon]$ with $0 < \varepsilon < 1/2$), $L(p, y) = -y\ln p - (1-y)\ln(1-p)$:
     $$c_0 = \ln(1-p_B) - \ln(1-p_A), \qquad w = \operatorname{logit}(p_B) - \operatorname{logit}(p_A).$$
   - **Spherical score** (as loss), $L(p, y) = -\frac{y p + (1-y)(1-p)}{r(p)}$ where $r(p) = \sqrt{p^2 + (1-p)^2}$:
     $$c_0 = \frac{1-p_B}{r(p_B)} - \frac{1-p_A}{r(p_A)}, \qquad w = \frac{1-2p_A}{r(p_A)} - \frac{1-2p_B}{r(p_B)}.$$
   - **Cost-weighted decision loss** at threshold $p_t \in (0,1)$, with $d(p) = \mathbf{1}\{p \ge p_t\}$ and $L(p,y) = d(p)[p_t(1-y) - (1-p_t)y]$ (equivalently $p_t d(p) - y d(p)$ up to a $p$-free constant $(1-p_t)y$ that cancels in the difference; more directly $L(p,y) = (1-p_t)y(1-d(p)) + p_t(1-y)d(p)$):
     $$c_0 = p_t (d_A - d_B), \qquad w = d_B - d_A.$$
   - **Integrated Schervish Cost (Integrated Net Benefit loss)** over $[a, b] \subseteq (0,1)$:
     $$L_{[a,b]}(p, y) = \frac{1}{b-a} \int_a^b L_{p_t}(p, y)\, dp_t.$$
     Defining $\tilde{p} = \operatorname{clip}(p, a, b)$, we have:
     $$c_0 = \frac{\tilde{p}_A^2 - \tilde{p}_B^2}{2(b-a)}, \qquad w = \frac{\tilde{p}_B - \tilde{p}_A}{b-a}.$$

2. *(Exact Sharp Bounds)* Over $\mathcal{Y}(u)$, define the flip-gain vectors:
   $$g_i^{(0)} = w_i \quad (i \in I_{t,0}), \qquad g_i^{(1)} = -w_i \quad (i \in I_{t,1}).$$
   Then the exact sharp minimum and maximum paired loss differences are:
   $$\underline{\Delta}_L(u) = \Delta_L(R) + \frac{1}{n}\sum_{t \in \mathcal{T}} \left( S_{t,0}^{\min}(u_{t,0}) + S_{t,1}^{\min}(u_{t,1}) \right),$$
   $$\overline{\Delta}_L(u) = \Delta_L(R) + \frac{1}{n}\sum_{t \in \mathcal{T}} \left( S_{t,0}^{\max}(u_{t,0}) + S_{t,1}^{\max}(u_{t,1}) \right),$$
   where for any finite vector $g$ and integer budget $k \ge 0$,
   $$S^{\min}(g, k) = \sum_{j=1}^{\min(k, |\{i: g_i < 0\}|)} g_{(j)}^\uparrow, \qquad S^{\max}(g, k) = \sum_{j=1}^{\min(k, |\{i: g_i > 0\}|)} g_{(j)}^\downarrow,$$
   with $g^\uparrow$ sorted ascending and $g^\downarrow$ sorted descending.

**Proof.**
*(1) Affine Identity.* For any $y \in \{0,1\}$, $L(p,y) = L(p,0) + [L(p,1)-L(p,0)]y$ holds identically. Taking the difference between $p_A$ and $p_B$ yields $c_0 + wy$. For the five rules:
- *Brier:* $p_A^2 - p_B^2 + [(p_A-1)^2 - (p_B-1)^2 - (p_A^2 - p_B^2)]y = (p_A^2 - p_B^2) + 2(p_B - p_A)y$.
- *Log-Loss:* $L(p,0) = -\ln(1-p)$, $L(p,1)-L(p,0) = -\ln p + \ln(1-p) = -\operatorname{logit}(p)$; subtracting $L(p_B,y)$ gives $c_0 = \ln(1-p_B) - \ln(1-p_A)$ and $w = \operatorname{logit}(p_B) - \operatorname{logit}(p_A)$.
- *Spherical:* $L(p,0) = -(1-p)/r(p)$, $L(p,1) = -p/r(p)$, so $L(p,1) - L(p,0) = (1-2p)/r(p)$; subtracting $p_B$ yields the stated $c_0, w$.
- *Cost-Weighted:* $L(p,y) = p_t d(p) + (1-p_t)y - d(p)y$; the term $(1-p_t)y$ cancels in $L(p_A,y) - L(p_B,y) = p_t(d_A - d_B) + (d_B - d_A)y$.
- *Integrated Schervish Cost:* By Fubini's theorem,
  $$\int_a^b p_t \mathbf{1}\{p \ge p_t\}\, dp_t = \int_a^{\tilde{p}} p_t\, dp_t = \frac{\tilde{p}^2 - a^2}{2}, \qquad \int_a^b \mathbf{1}\{p \ge p_t\}\, dp_t = \tilde{p} - a.$$
  Taking the difference between $p_A$ and $p_B$ cancels $a^2/2$ and $a$; dividing by $(b-a)$ yields $c_0 = \frac{\tilde{p}_A^2 - \tilde{p}_B^2}{2(b-a)}$ and $w = \frac{\tilde{p}_B - \tilde{p}_A}{b-a}$. Note that setting $[a,b] = [0,1]$ yields $\frac{1}{2}$ Brier score identically (Schervish, 1989).

*(2) Separability & Exact Integrality.* Rewrite $Y_i$ via binary flip indicators $f_i = |Y_i - R_i| \in \{0,1\}$. Specifically, for $i \in I_{t,0}$ we have $Y_i = f_i$, so $w_i Y_i = w_i R_i + w_i f_i$; for $i \in I_{t,1}$ we have $Y_i = 1 - f_i$, so $w_i Y_i = w_i R_i - w_i f_i$. Hence:
$$\Delta_L(Y) = \Delta_L(R) + \frac{1}{n} \sum_{t \in \mathcal{T}} \left( \sum_{i \in I_{t,0}} w_i f_i + \sum_{i \in I_{t,1}} (-w_i) f_i \right).$$
The constraint set $\mathcal{Y}(u)$ decouples completely across the $2T$ disjoint cells $I_{t,r}$, each imposing a single cardinality constraint $\sum_{i \in I_{t,r}} f_i \le u_{t,r}$ with $f_i \in \{0,1\}$. By the total unimodularity of the cardinality constraint (equivalently, optimization over a uniform matroid), minimizing (resp. maximizing) a linear function over $\{f \in \{0,1\}^m : \sum_i f_i \le k\}$ is solved exactly by selecting the at most $k$ strictly negative (resp. strictly positive) entries of largest magnitude. Using quickselect (`np.partition`) takes $O(n)$ time; sorting for prefix reuse takes $O(n\log n)$. $\square$

---

## Proposition 1 — Exact 2D Coupled $(\mathrm{Se}_t, \mathrm{Sp}_t)$ Sweep, Scalar Breakdown $\epsilon^*$ & 2D Frontier

**Statement.**
*(a) Coupled Sensitivity/Specificity Polytope.* Suppose tier $t$ satisfies empirical sensitivity and specificity lower bounds $\mathrm{Se}_t(Y) \ge \underline{\mathrm{Se}}_t$ and $\mathrm{Sp}_t(Y) \ge \underline{\mathrm{Sp}}_t$ (for $\underline{\mathrm{Se}}_t, \underline{\mathrm{Sp}}_t \in [0,1]$). Let $u_{t,0} = \sum_{i \in I_{t,0}} Y_i \in \{0,\dots,n_{t,0}\}$ (false negatives of $R$) and $u_{t,1} = \sum_{i \in I_{t,1}} (1-Y_i) \in \{0,\dots,n_{t,1}\}$ (false positives of $R$). Then:
$$\mathrm{Se}_t(Y) = \frac{n_{t,1} - u_{t,1}}{n_{t,1} - u_{t,1} + u_{t,0}} \ge \underline{\mathrm{Se}}_t \iff u_{t,0} \le \left\lfloor \frac{1-\underline{\mathrm{Se}}_t}{\underline{\mathrm{Se}}_t}(n_{t,1} - u_{t,1}) \right\rfloor,$$
$$\mathrm{Sp}_t(Y) = \frac{n_{t,0} - u_{t,0}}{n_{t,0} - u_{t,0} + u_{t,1}} \ge \underline{\mathrm{Sp}}_t \iff u_{t,0} \le \left\lfloor n_{t,0} - \frac{\underline{\mathrm{Sp}}_t}{1-\underline{\mathrm{Sp}}_t} u_{t,1} \right\rfloor,$$
(with natural boundary conventions at $0$ and $1$). Consequently, the exact sharp bounds over all $Y \in \{0,1\}^n$ satisfying $(\underline{\mathrm{Se}}_t, \underline{\mathrm{Sp}}_t)$ are obtained in $O(n\log n)$ time by precomputing prefix sums $P_{t,r}^{\min}(k), P_{t,r}^{\max}(k)$ once and sweeping $u_{t,1} \in \{0,\dots,n_{t,1}\}$ with $u_{t,0}^{\max}(u_{t,1}) = \min(n_{t,0}, u_{t,0}^{\mathrm{Se}}, u_{t,0}^{\mathrm{Sp}})$.

*(b) Monotonicity, Breakdown Scalar $\epsilon^*$, and 2D Breakdown Frontier.* Let $u_{t,r}(\epsilon) = \lfloor \min(1, \alpha_{t,r}\epsilon)\, n_{t,r} \rfloor$ for nonnegative tier weights $\alpha_{t,r} \ge 0$. Then $\overline{\Delta}_L(u(\epsilon))$ is monotonically non-decreasing and $\underline{\Delta}_L(u(\epsilon))$ is monotonically non-increasing in $\epsilon$. Therefore, assuming $\Delta_L(R) \neq 0$, the exact minimum breakdown error rate
$$\epsilon^* = \inf\big\{\epsilon \ge 0 : 0 \in [\underline{\Delta}_L(u(\epsilon)),\, \overline{\Delta}_L(u(\epsilon))]\big\} \in [0, \infty]$$
is uniquely defined and found to precision $O(2^{-M})$ in $M$ evaluations of precomputed prefix arrays ($O(T M)$ after the initial $O(n\log n)$ sort). Similarly, for any two active cells $(t_x, r_x)$ and $(t_y, r_y)$, the 2D breakdown frontier
$$\partial\mathcal{F}^* = \big\{(\epsilon_x, \epsilon_y) \in [0,1]^2 : \epsilon_y^*(\epsilon_x) = \inf\{\epsilon_y \ge 0 : \text{winner reverses at } (\epsilon_x, \epsilon_y)\}\big\}$$
is a monotonically non-increasing step curve separating the *Alloy-Proof* dominance region from the *Reversible* region.

**Proof.**
*(a)* For any $Y$ with flip counts $(u_{t,0}, u_{t,1})$, the confusion counts of $R$ against $Y$ in tier $t$ are $\mathrm{TP} = n_{t,1} - u_{t,1}$, $\mathrm{FN} = u_{t,0}$, $\mathrm{TN} = n_{t,0} - u_{t,0}$, and $\mathrm{FP} = u_{t,1}$. Cross-multiplying $\mathrm{TP}/(\mathrm{TP}+\mathrm{FN}) \ge \underline{\mathrm{Se}}_t$ and $\mathrm{TN}/(\mathrm{TN}+\mathrm{FP}) \ge \underline{\mathrm{Sp}}_t$ (both denominators nonnegative) yields the stated linear upper bounds on $u_{t,0}$. For fixed $u_{t,1}$, Theorem 1 shows that $P_{t,0}^{\min}(k)$ is non-increasing and $P_{t,0}^{\max}(k)$ is non-decreasing in $k \in \{0,\dots,u_{t,0}^{\max}(u_{t,1})\}$. Hence the optimal choice of $u_{t,0}$ for any feasible $u_{t,1}$ is attained directly at the upper envelope $k = u_{t,0}^{\max}(u_{t,1})$. Sweeping all integers $u_{t,1} \in \{0,\dots,n_{t,1}\}$ therefore yields the exact integer optimum across the entire coupled $(\mathrm{Se}_t, \mathrm{Sp}_t)$ polytope without LP relaxation gap.

*(b)* Since $\mathcal{Y}(u(\epsilon_1)) \subseteq \mathcal{Y}(u(\epsilon_2))$ whenever $\epsilon_1 \le \epsilon_2$, the infimum is non-increasing and the supremum is non-decreasing. Thus the indicator $\mathbf{1}\{0 \in [\underline{\Delta}_L(u(\epsilon)), \overline{\Delta}_L(u(\epsilon))]\}$ is a monotone step function in $\epsilon$, so bisection converges exactly to $\epsilon^*$. For the 2D frontier, raising $\epsilon_x$ enlarges the feasible set in cell $(t_x, r_x)$, which can only decrease the minimum additional budget $\epsilon_y^*(\epsilon_x)$ required in cell $(t_y, r_y)$ to cross zero. $\square$

---

## Theorem 2 — Conditional-Independence Mirage Theorem

**Statement.**
Suppose tier $t$ has population sensitivity $\mathrm{Se}_t = P(R=1 \mid Y=1, T=t)$ and specificity $\mathrm{Sp}_t = P(R=0 \mid Y=0, T=t)$ with $\mathrm{Se}_t + \mathrm{Sp}_t > 1$, and consider the classical Rogan–Gladen / Natarajan adjusted estimator (even with *oracle* knowledge of $\mathrm{Se}_t, \mathrm{Sp}_t$):
$$\hat{\Delta}_{\mathrm{RG}} = \frac{1}{n} \sum_{i=1}^n \left( c_0(p_i^{(A)}, p_i^{(B)}) + w(p_i^{(A)}, p_i^{(B)}) \frac{R_i - (1-\mathrm{Sp}_{T_i})}{\mathrm{Se}_{T_i} + \mathrm{Sp}_{T_i} - 1} \right).$$
Let $e_i = R_i - Y_i \in \{-1, 0, +1\}$. Then the exact expectation bias of $\hat{\Delta}_{\mathrm{RG}}$ relative to the true paired loss difference $\Delta_L(Y)$ is:
$$\mathbb{E}\!\left[\hat{\Delta}_{\mathrm{RG}} - \Delta_L(Y)\right] = \sum_{t=1}^T \frac{P(T=t)}{\mathrm{Se}_t + \mathrm{Sp}_t - 1} \sum_{y \in \{0,1\}} P(Y=y \mid T=t)\,\operatorname{Cov}(w,\, R - Y \mid T=t, Y=y).$$
Moreover, if $\mathbb{E}[\Delta_L(Y)] < 0$ (Model A truly beats B) yet the bias $B_{\mathrm{RG}} = \mathbb{E}[\hat{\Delta}_{\mathrm{RG}} - \Delta_L(Y)]$ satisfies $B_{\mathrm{RG}} > |\mathbb{E}[\Delta_L(Y)]|$, then as $n \to \infty$, any consistent $(1-\delta)$ CI centered at $\hat{\Delta}_{\mathrm{RG}}$ has:
$$\mathbb{P}\!\left(\mathbb{E}[\Delta_L(Y)] \in \mathrm{CI}_{\mathrm{RG}}\right) \to 0 \qquad \text{and} \qquad \mathbb{P}\!\left(\hat{\Delta}_{\mathrm{RG}} \text{ certifies } B \prec A\right) \to 1.$$

**Proof.**
Condition on $(T=t, Y=y)$. Note that:
$$\mathbb{E}[R \mid T=t, Y=1] = \mathrm{Se}_t \implies \mathbb{E}\!\left[\frac{R - (1-\mathrm{Sp}_t)}{\mathrm{Se}_t + \mathrm{Sp}_t - 1} - Y \,\middle|\, T=t, Y=1\right] = \frac{\mathrm{Se}_t + \mathrm{Sp}_t - 1}{\mathrm{Se}_t + \mathrm{Sp}_t - 1} - 1 = 0,$$
$$\mathbb{E}[R \mid T=t, Y=0] = 1 - \mathrm{Sp}_t \implies \mathbb{E}\!\left[\frac{R - (1-\mathrm{Sp}_t)}{\mathrm{Se}_t + \mathrm{Sp}_t - 1} - Y \,\middle|\, T=t, Y=0\right] = 0.$$
Therefore, for each $(t, y)$, the mean of $\tilde{Y} - Y$ (where $\tilde{Y} = \frac{R-(1-\mathrm{Sp}_t)}{\mathrm{Se}_t+\mathrm{Sp}_t-1}$) is identically zero! By the covariance identity $\mathbb{E}[w(\tilde{Y}-Y)] = \operatorname{Cov}(w, \tilde{Y}-Y) + \mathbb{E}[w]\mathbb{E}[\tilde{Y}-Y]$:
$$\mathbb{E}[w(\tilde{Y} - Y) \mid T=t, Y=y] = \operatorname{Cov}\!\left(w,\, \frac{R - (1-\mathrm{Sp}_t)}{\mathrm{Se}_t + \mathrm{Sp}_t - 1} - y \,\middle|\, T=t, Y=y\right) = \frac{\operatorname{Cov}(w,\, R - Y \mid T=t, Y=y)}{\mathrm{Se}_t + \mathrm{Sp}_t - 1}.$$
Taking expectations over $(T, Y)$ via the law of total expectation yields the exact bias formula. Notice that when $(p_A, p_B) \perp R \mid (Y, T)$, every covariance term vanishes; conversely, under incorporation bias (where a reference grader agrees more often with Model B than with Model A on difficult lesions), $\operatorname{Cov}(w, R-Y \mid T, Y)$ is nonzero and persists regardless of $n$, causing $\hat{\Delta}_{\mathrm{RG}}$ to converge in probability to $\mu_{\mathrm{true}} + B_{\mathrm{RG}}$ while the bootstrap CI width shrinks as $O(n^{-1/2})$. Hence if $B_{\mathrm{RG}} > |\mu_{\mathrm{true}}|$, the CI misses $\mu_{\mathrm{true}}$ and lies strictly on the wrong side of zero with probability tending to $1$. $\square$

---

## Theorem 3 — Finite-Sample $(1-\delta)$ PAC Envelopes, Imbens–Manski Population CIs & Cluster-Robust Error Budgets

**Statement.**
*(a) IID Exact Clopper–Pearson + Binomial PAC Budgets.* Suppose cell $(t, r)$ has $n_{t,r}$ observations and error rate $p_{t,r} = P(Y \neq r \mid T=t, R=r)$. Let $\mathcal{A}$ be the set of $C$ active imperfect cells. Allocate failure probability $\alpha_c = \delta / C$ per cell:
- If an external/internal paired double-reference audit observes $k_c$ errors in $m_c$ independent lesions of cell $c$, let $\bar{p}_c$ be the one-sided Clopper–Pearson upper bound at level $1 - \alpha_c/2$ (i.e., $\mathrm{Beta}_{1-\alpha_c/2}(k_c+1, m_c - k_c)$, or $1$ if $k_c = m_c$), and set $u_c^{\mathrm{PAC}}$ to the smallest integer $u$ with $\mathbb{P}(\mathrm{Bin}(n_c, \bar{p}_c) \le u) \ge 1 - \alpha_c/2$.
- If a fixed valid upper error rate $\bar{p}_c$ is supplied, set $u_c^{\mathrm{PAC}}$ to the smallest integer $u$ with $\mathbb{P}(\mathrm{Bin}(n_c, \bar{p}_c) \le u) \ge 1 - \alpha_c$.

Then, conditionally on the audit and sample tier counts, $\mathbb{P}(Y^* \in \mathcal{Y}(u^{\mathrm{PAC}})) \ge 1 - \delta$, and hence
$$\mathbb{P}\!\left(\Delta_L(Y^*) \in [\underline{\Delta}_L(u^{\mathrm{PAC}}),\, \overline{\Delta}_L(u^{\mathrm{PAC}})]\right) \ge 1 - \delta.$$

*(b) Imbens–Manski (2004) Population Confidence Interval.* For super-population inference on $\mu_L = \mathbb{E}[\Delta_L(Y)]$ when true sharp bounds satisfy $\mu_L \in [\mu_{\mathrm{lo}}, \mu_{\mathrm{hi}}]$ with width $L_0 = \mu_{\mathrm{hi}} - \mu_{\mathrm{lo}}$, let $(\hat{\Delta}_{\mathrm{lo}}, \hat{\Delta}_{\mathrm{hi}})$ be the sample sharp bounds and $(\hat{\sigma}_{\mathrm{lo}}, \hat{\sigma}_{\mathrm{hi}})$ their bootstrap standard errors (patient-clustered when multiple lesions share a patient). Let $\bar{c}_n \in [z_{1-\delta}, z_{1-\delta/2}]$ uniquely solve:
$$\Phi\!\left(\bar{c}_n + \frac{\hat{\Delta}_{\mathrm{hi}} - \hat{\Delta}_{\mathrm{lo}}}{\max(\hat{\sigma}_{\mathrm{lo}}, \hat{\sigma}_{\mathrm{hi}})}\right) - \Phi(-\bar{c}_n) = 1 - \delta.$$
Then $\mathrm{CI}_{\mathrm{IM}} = [\hat{\Delta}_{\mathrm{lo}} - \bar{c}_n \hat{\sigma}_{\mathrm{lo}},\; \hat{\Delta}_{\mathrm{hi}} + \bar{c}_n \hat{\sigma}_{\mathrm{hi}}]$ achieves asymptotically uniform $(1-\delta)$ coverage of the true parameter $\mu_L$ across both point-identified ($L_0 = 0$) and partially identified ($L_0 > 0$) regimes.

*(c) Cluster-Robust Finite-Sample Error Budget (Arbitrary Intra-Patient Correlation).* Suppose cell $(t, r)$ contains $n_c$ lesions partitioned across $G$ **independent patients** (clusters) of sizes $m_1, \dots, m_G$ with $\sum_{g=1}^G m_g = n_c$. Let $X_g = \sum_{i \in g} \mathbf{1}\{Y_i \neq r\} \in [0, m_g]$ be the number of misclassified lesions in patient $g$, with marginal upper error rate $\mathbb{E}[X_g] \le \bar{p}_c m_g$ under **arbitrary intra-patient correlation**. Define $S_2 = \sum_{g=1}^G m_g^2$ and $m_{\max} = \max_g m_g$. Then for any $\alpha \in (0,1)$, both of the following upper bounds satisfy $\mathbb{P}(\sum_g X_g > u) \le \alpha$:
1. *(Weighted Hoeffding)* $u_{\mathrm{H}} = \left\lceil \bar{p}_c n_c + \sqrt{\frac{1}{2} S_2 \ln(1/\alpha)} \right\rceil$,
2. *(Cluster-Bernstein with worst-case variance $V = \bar{p}_c(1-\bar{p}_c) S_2$ for $\bar{p}_c \le 1/2$, or $V = \frac{1}{4}S_2$ for $\bar{p}_c > 1/2$)*:
   $$u_{\mathrm{B}} = \left\lceil \bar{p}_c n_c + \frac{m_{\max} \ln(1/\alpha)}{3} + \sqrt{\left(\frac{m_{\max}\ln(1/\alpha)}{3}\right)^2 + 2 V \ln(1/\alpha)} \right\rceil.$$
Hence $u_c^{\mathrm{cluster}} = \min(n_c, u_{\mathrm{H}}, u_{\mathrm{B}})$ is distribution-free valid at level $1 - \alpha$ under arbitrary intra-patient correlation (and collapses cleanly to tight rates when $\bar{p}_c$ is small).

**Proof.**
*(a)* For an audited cell, by independence of the audit and target samples, the event $\{p_{t,r} > \bar{p}_c\}$ has probability $\le \alpha_c/2$, and conditionally on $\{p_{t,r} \le \bar{p}_c\}$, stochastic dominance of $\mathrm{Bin}(n_c, p_{t,r})$ by $\mathrm{Bin}(n_c, \bar{p}_c)$ gives $\mathbb{P}(\text{errors}_c > u_c^{\mathrm{PAC}}) \le \alpha_c/2$. A union bound over the two terms and over all $C$ active cells gives $\mathbb{P}(Y^* \notin \mathcal{Y}(u^{\mathrm{PAC}})) \le \sum_{c=1}^C \alpha_c = \delta$.

*(b)* Follows directly from Imbens & Manski (2004, *Econometrica*, Lemma 4), replacing equal standard errors with $\max(\hat{\sigma}_{\mathrm{lo}}, \hat{\sigma}_{\mathrm{hi}})$ (which is strictly conservative or exact when $\hat{\sigma}_{\mathrm{lo}} \approx \hat{\sigma}_{\mathrm{hi}}$) and using bootstrap standard errors for both IID and patient-cluster sampling.

*(c)* Because $X_g \in [0, m_g]$ are independent across patients $g=1,\dots,G$, Hoeffding's lemma yields $\mathbb{P}(\sum_g (X_g - \mathbb{E}[X_g]) \ge t) \le \exp(-2t^2 / \sum_g m_g^2)$, giving $u_{\mathrm{H}}$. For Bernstein's inequality, note that for any random variable $X_g \in [0, m_g]$ with mean $\mu_g = q_g m_g \le \bar{p}_c m_g$, convexity of $x \mapsto x^2$ implies $\mathbb{E}[X_g^2] \le m_g \mathbb{E}[X_g] = m_g^2 q_g$, so
$$\operatorname{Var}(X_g) \le m_g^2 q_g (1 - q_g).$$
Since $q \mapsto q(1-q)$ is increasing on $[0, 1/2]$ and attains its maximum $1/4$ at $q = 1/2$, we have $\operatorname{Var}(X_g) \le m_g^2 \bar{p}_c(1-\bar{p}_c)$ when $\bar{p}_c \le 1/2$ and $\operatorname{Var}(X_g) \le m_g^2 / 4$ otherwise. Applying Bernstein's inequality with centered summands bounded above by $m_{\max}$ gives $\mathbb{P}(\sum_g (X_g - \mathbb{E}[X_g]) \ge t) \le \exp\!\left(-\frac{t^2/2}{V + m_{\max} t / 3}\right)$. Solving $\frac{t^2/2}{V + m_{\max} t / 3} = \ln(1/\alpha)$ yields the exact positive root $t = \frac{m_{\max} \ln(1/\alpha)}{3} + \sqrt{\left(\frac{m_{\max}\ln(1/\alpha)}{3}\right)^2 + 2 V \ln(1/\alpha)}$, hence $u_{\mathrm{B}}$. Because $u_{\mathrm{H}}$ and $u_{\mathrm{B}}$ are deterministic functions of $(m_1,\dots,m_G, \bar{p}_c, \alpha)$, taking $u_c^{\mathrm{cluster}} = \min(n_c, u_{\mathrm{H}}, u_{\mathrm{B}})$ preserves validity at level $1 - \alpha$ without any extra union bound (pick whichever deterministic upper bound is tighter prior to seeing the data). $\square$

---

## Corollary 1 — Zero-Multiplicity Multi-Model Tournament & Strict Partial Order Hasse DAG

**Statement.**
Consider $K \ge 2$ models $\{M_1, \dots, M_K\}$ evaluated on the same alloyed dataset $\mathcal{D}$ with a single PAC polytope $\mathcal{Y}(u^{\mathrm{PAC}}(\delta))$ constructed via Theorem 4(a) or 4(c), and a family of proper scoring rules $\mathcal{L}$. Define the certified dominance relation:
$$M_a \prec_{\mathcal{L}} M_b \iff \overline{\Delta}_L(M_a, M_b;\, u^{\mathrm{PAC}}(\delta)) < 0 \quad (\text{for a given } L \in \mathcal{L}).$$
Then:
1. *(Zero Multiplicity Penalty at Sample Level)* With probability at least $1 - \delta$ over the audit and error realization, **simultaneously** for **all** $\binom{K}{2}$ model pairs and **all** scoring rules $L \in \mathcal{L}$ (even $|\mathcal{L}| = \infty$):
   $$\Delta_L(M_a, M_b; Y^*) \in [\underline{\Delta}_L(M_a, M_b; u^{\mathrm{PAC}}),\, \overline{\Delta}_L(M_a, M_b; u^{\mathrm{PAC}})],$$
   and hence **no** certified edge $M_a \prec_L M_b$ is reversed on the true latent labels $Y^*$.
2. *(Strict Transitivity & Acyclicity / Hasse DAG)* For any fixed $L \in \mathcal{L}$, $\prec_L$ is a **strict partial order** (irreflexive, asymmetric, and transitive). Its directed graph is therefore guaranteed to be a **Directed Acyclic Graph (DAG)** admitting a unique minimal Hasse diagram.
3. *(Population FWER Extension)* For super-population pairwise dominance across $P = \binom{K}{2}$ pairs, applying Holm–Bonferroni step-down adjustment to one-sided Imbens–Manski endpoint bounds controls the family-wise error rate at level $\delta$.

**Proof.**
*(1)* The failure event of Theorem 4(a)/(c) is $\mathcal{E}^c = \{Y^* \notin \mathcal{Y}(u^{\mathrm{PAC}}(\delta))\}$, which depends solely on $(T, R, Y^*)$ and is **completely independent** of the model predictions $\{p^{(k)}\}_{k=1}^K$ and the scoring rule $L$. On the event $\mathcal{E}$ (which has probability $\ge 1 - \delta$), every deterministic optimization over $Y \in \mathcal{Y}(u^{\mathrm{PAC}})$ necessarily brackets $Y^*$, regardless of how many pairs $\binom{K}{2}$ or rules $L$ are queried.

*(2)* Suppose $M_a \prec_L M_b$ and $M_b \prec_L M_c$. Then for **every** $Y \in \mathcal{Y}(u)$,
$$\Delta_L(M_a, M_c; Y) = \Delta_L(M_a, M_b; Y) + \Delta_L(M_b, M_c; Y) \le \overline{\Delta}_L(M_a, M_b; u) + \overline{\Delta}_L(M_b, M_c; u) < 0.$$
Taking the supremum over $Y \in \mathcal{Y}(u)$ gives $\overline{\Delta}_L(M_a, M_c; u) < 0$, so $M_a \prec_L M_c$. Irreflexivity follows from $\Delta_L(M_a, M_a; Y) = 0$. Asymmetry and acyclicity follow immediately from irreflexivity and transitivity (any cycle $M_1 \prec \dots \prec M_r \prec M_1$ would imply $M_1 \prec M_1$, contradiction).

*(3)* Standard Holm–Bonferroni (1979) closure applied to valid pairwise Imbens–Manski p-values controls FWER $\le \delta$ for any dependence structure across pairs. $\square$
