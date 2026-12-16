# PDE-Refiner
Final project for Scientific Machine Learning and Simulation Intelligence @
University of Trieste.

## Overall idea
Neural Operators, despite being a powerful tool for learning time-dependent solutions of Partial Differential Equations (PDEs), lack of stability in long-term spatio-temporal predictions, and fail to reconstruct its *details*, i.e., high frequencies with low amplitude.  

This project, heavily based on [^1], tries to overcome this problem by adopting an iterative *refinement* strategy: a neural operator $\text{NO}$ learns a first *candidate* PDE solution $\hat u$, and improves it by subtracting some (learned) gaussian noise for a fixed number of steps $K$. 

To provide a stronger analysis, PDE-Refiner results are compare with non-refined models, over different $\text{NO}$ architectures, different physical systems, and against other PDE solvers, including linear ROM, Non-Intrusive ROM (NIROM) and AutoencoderROM.

As later discussed, the model can be seen as probabilisxtic since it generates different trajectories when trying different rollouts.
Thus, this information can be used to build conformal sets, that provide reconstruction guarantees with a given uncertainty quantity $\alpha$.  
Thus, I have implemented a sample-based trajectory Conformal Prediction scheme, that allows for introducing uncertainty quantification in model's predictions.

**N.B.**: in the notes below, I will consider for brevity a PDE solution $u(t)$, omitting its spatial component $x$. Obviously, each solution is trained over a discretized grid having $N_x$ points. 

## Model
PDE-Refiner adopts a single $\text{NO}$ architecture for iteratively learning the PDE solution, over a given spatial (discretized) domain, at a given time $t$.  
At the beginning, the $\text{NO}$ accepts in input four arguments:  
1. The PDE solution at the previous time step: $u(t-\Delta t)$. During rollout, this means the previous PDE-Refiner solution, $\hat u(t-\Delta t)$, which can be arbitrarily wrong.
2. The first candidate solution $\hat u^0(t) = \pmb{0}$
3. The iteration scalar index $k=0$, whose dimension is expanded using sinusoidal embeddings and a small MLP, and the resulting vector is then passed through a FiLM [^2] operation, linear with learned weights.
4. The PDE parameters $\pmb \mu$.

The model thus outputs its second candidate solution $\hat u^1(t)$.
Now the refinement procedure starts.  
For $K$ refinement steps:
1. We modify the candidate solution by applying some gaussian noise $\varepsilon \sim \mathcal N(0, 1)$, rescaled by a given deviation $\sigma_k$, depending on the refinement step (at the first refinement step, $k=1$), so to obtain $\tilde u^k(t)$.
2. We pass $u(t-\Delta t)$, $\tilde u^k(t)$ and $k$ to the $\text{NO}$, and get the noise estimation $\hat \varepsilon_k$.
3. The noise $\hat \varepsilon_k$ is subtracted to $\tilde u^k(t)$ so to get the following candidate solution $\hat u^{k+1}(t)$.

We can use two main different losses to train the $\text{NO}$. 
- The **explicit** approach lets the model learn the initial MSE error between FOM solution and model's prediction ($k=0$), and the injected noise at the refinement steps $k > 0$:  
$$
\mathcal L(\theta, u, t) = \mathbb E_x\big[||u(t) - \hat u^1(t)||_2^2 \big] + \mathbb E_{k \sim U\{1,\dots, K\},\; \varepsilon_k \sim \mathcal N(0, 1)} \big[||\varepsilon_k - \text{NO}\big(u(t-\Delta t), u(t) + \sigma_k \varepsilon_k  , \mu, k \big) ||_2^2 \big]
$$
- The **v-prediction** approach instead treats the model as a Denoising Diffusion Probabilistic Model (DDPM) [^3]. In this case the loss reads as:

$$
\mathcal{L}(\theta, v) \;=\; \mathbb{E}_{k \sim \mathcal{U}\{0,\dots,K\},\; \varepsilon \sim \mathcal{N}(\mathbf{0}, I)} \big[||v_k \;-\; \text{NO} \big(y_k, u(t-\Delta t), \mu, k \big) ||_2^2\big]
$$

where:

$$
\begin{align}
v_k &= \sqrt{a_s} \varepsilon_k - \sqrt{1-a_s} u(t) \\ 
y_k &= \sqrt{a_s} u(t) + \sqrt{1-a_s} \varepsilon_k \\ 
a_s &= \prod_{i=0}^s \alpha_i \approx 1-\sigma_k^2 \\ 
\alpha_s &= 1-\beta_s \\ 
\beta_s &= (\sigma^2_\min)^{(K-s)/K} \\ 
s &= K-k
\end{align}
$$

Basically, this approach lets the model look at one "single" overall objective.  
At $k=0$, $\beta_s = 1, \alpha_s = a_s = 0$, so $v_0 \equiv - u(t)$ and $y_0 = \varepsilon_0$; this implies that, in this case, $\hat u^0(t) = \varepsilon_0$, i.e., the starting candidate solution should be just pure noise instead of a line.   
This approach trains more stable models and, for this reason, I have always used this choice in the experiments.

The paper uses a scheduled exponential decay for the noise variance $\sigma_k^2 = (\sigma^2_\min)^{k/K}$, where $\sigma^2_\min$ is an hyper-parameter which depends on the PDE to solve.  
Usually, the number of refinement steps is "small"; in the project I have always set $K=3$.  
Different $\text{NO}$ can be used; in the paper they focused on U-Net $\text{NO}$ and Fourier $\text{NO}$, I have also tested DeepONet. 

## Uncertainty Quantification
Each PDE-Refiner rollout produces a different trajectory; if the system underlying the PDE is chaotic (as the *Kuramoto-Sivashinsky* equation presented below), this difference can be very heavy. 
This represents a problem for the neural solvers, thus, we would like to have some guarantees about the models' quality of reconstruction.  
Here, I have worked with Conformal Prediction for practice. 

The implemented approach grounds into a couple of points.  
Firstly, we are basically dealing with (spatio-) temporal series, so points are naturally not *exchangeable*. Secondly, the chaoticity of the systems could lead to very different predictions with just a small perturbation applied on the initial conditions.   
Thus, adopting the common Conformal Prediction would lead to useless conformal bounds.  
Instead, we can use **sample-based trajectories** Conformal Prediction [^4].

Basically, starting from a common initial condition $u(0) = u_0$ we compute $M$ trajectories over time $\{\hat u(t)_m\}_{m \in \{1,\dots,M\}}$.  
Each $m$-th trajectory defines a ball $\mathcal B_m\big(\hat u(t)_m, r(t)\big)$, where $r(t)$ is calibrated using the conformal set, so that the overall Conformal Set reads as an union of those balls:
$$
\mathcal{C}(t) \;=\; \bigcup_{m=1}^{M} \mathcal B_m \big(\hat{u}_m(t),\; r(t)\big) \;=\; \left\{u: \min_{1 \le m \le M} \left\|u - \hat{u}_m(t)\right\|_\infty \le r(t)\right\}
$$
At the end of the story, we get a guarantee in the form of:
$$\mathbb{P}\!\left[\forall t \in \{1, \dots, T\},\;\; u_{\mathrm{FOM}}(t) \in \mathcal{C}_t(x_{\mathrm{test}})\right] \;\ge\; 1 - \alpha,$$
where:
$$
\begin{align}
r(t) &= 
\begin{cases} 
    0, & t = 0, \\ 
    \hat{q}_{1-\alpha}\big(\hat{\sigma}^{\mathrm{rms}}(t) + \varepsilon \big),      & t = 1, \dots, T 
\end{cases} \\
\hat{\sigma}^{\mathrm{rms}}(t) &= \sqrt{ \frac{1}{N_x} \sum_{n=1}^{N_x} \bigg[ \frac{1}{M} \sum_{m=1}^{M} \Big( \hat{u}_m^{(n)}(t) - \bar{u}^{(n)}(t)\Big)^2 \bigg]} \\
\hat{q}_{1-\alpha} &= \begin{cases} S_{(k_\alpha)} & \text{if } k_\alpha \le n_{\mathrm{cal}}, \\ +\infty & \text{otherwise.} \end{cases} \\
k_\alpha &= \left\lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \right\rceil \\ 
S_i &= \max_{1 \le t \le T}\; \frac{\max_{1 \le n \le N_x} \min_{1 \le m \le M} \left|u_i^{(n)}(t) - \hat{u}^{(n)}_{i,m}(t)\right|}{\hat{\sigma}^{\mathrm{rms}}_i(t) + \varepsilon}
\end{align} 
$$
Meaning: with probability at least $1 - \alpha$, at every time step $t = 1 \dots T$, at least one of the $M$ sampled trajectories stays within distance $r(t)$ of the true FOM solution.

This radius is space-dependent, i.e., it should be $r(t,x)$, and can thus differ from point to point; this can be useful, e.g., if boundary conditions produce sudden peaks. 
At the same time, this spatial dependency can heavily effect the amplitude of the conformal set, so I preferred apply a spatial normalization.


## Systems
I breifly present here the systems on which PDE-Refiner is tested on.  
Both are 1-D system (useful for both having a fast training and for properly visualizing the results).  
In both cases I used a fixed spatial grid ($x \in [0, 64]$ with $N_x = 256$ points) and dataset split ($128$ trajectories in training, $24$ for validation/calibration, and $24$ for testing).  
Both Full-Order Models (FOMs) are integrated via a Pseudo-Spectral Integrating-Factor RK4 (IFRK4) solver with $2/3$ *de-aliasing*, meaning that wavenumbers above $N_x / 3 = 85$ are zeroed out to prevent the aliasing effect in $u u_x$.

### Kuramoto-Sivashinsky
The 1D Kuramoto-Sivashinsky (KS) equation is a fourth-order nonlinear PDE presenting chaotic behaviour and instabilities:
$$
u_t + u u_x + u_{xx} + \nu u_{xxxx} = 0, \qquad u(0, t) = u(L, t).
$$
Its unique free parameter is the *viscosity* $\nu$, which in the project is sampled uniformly in $\nu \in [0.8, 1.2]$.   

The initial condition is a random 10-mode periodic Fourier function, evolved through a $1000$-step warmup ($\Delta t = 0.02$) to reach the chaotic attractor, with zero-mean enforced. Snapshots are saved every $\Delta\tau = 0.4$; models are trained on $t \in [0, 50\,\text{s}]$ and rolled out autoregressively to $T = 120\,\text{s}$ ($300$ steps). This setup follows the paper implementation for most of the details. 


### Korteweg-de Vries
The 1D Korteweg-de Vries (KdV) equation is a third-order nonlinear PDE modeling weakly nonlinear and dispersive waves:
$$
u_t + u u_x + \delta^2 u_{xxx} = 0, \qquad u(0, t) = u(L, t).
$$
Its free parameter is the dispersion coefficient $\delta$, sampled uniformly in $\delta \in [0.8, 1.2]$. Unlike the dissipative KS equation, KdV is **Hamiltonian and non-dissipative**.  
The goal here is a bit different: KdV is simpler than KS, but requires to preserve the energy of the system, and its dispersive phase speeds without introducing artificial numerical dissipation.

The initial condition is here set using random 6-mode periodic Fourier function. 
Because of the lack of chaotic attractors, no warmup is necessary.
The system is integrated with $\Delta t = 0.01$ and saved every $\Delta\tau = 0.2$; models are trained on $t \in [0, 20\,\text{s}]$ and rolled out to $T = 40\,\text{s}$ ($200$ steps). 




## Bibliography
[^1]: Lippe P. et al., 2023, **PDE-Refiner: Achieving Accurate Long Rollouts with Neural PDE Solvers**, *Advances in NeurIPS 2023*  

[^2]: Perez E. et al., 2018, **FiLM: Visual Reasoning with a General Conditioning Layer**, *Thirty-second AAAI Conference on Artificial Intelligence 2018* 

[^3]: Ho J. et al., 2020, **Denoising Diffusion Probabilistic Models**, *Conference in NeurIPS 2020*

[^4]: Wang Z. et al., 2023, **Probabilistic Conformal Prediction Using Conditional Random Samples**, *Proceedings in AISTATS 2023*
