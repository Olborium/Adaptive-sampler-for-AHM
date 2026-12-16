<!-- Generated from physics.md by auxiliary/build_github_markdown.py. Edit the original and regenerate this edition. -->

# TST sphaleron rate in the Abelian Higgs model

We measure the transition-state-theory (TST) rate of sphaleron crossings in the
classical $(1+1)$-dimensional Abelian Higgs model (AHM). We choose the dividing
surface that separates basins of attraction of Chern–Simons (CS) vacua. These
basins are determined by a nonperturbative cooling procedure, gradient descent
(GD). Configurations are sampled in thermal equilibrium, and small displacements
test whether they lie near the surface. At low temperature, thermal sampling
is inefficient, and a neural network (NN) is used to improve it by learning a
bias that favours configurations close to the surface. The equilibrium-flux
approach is motivated by [[1](https://arxiv.org/abs/2210.05507)]; multicanonical
sampling of sphaleron barriers is discussed in [[2](https://arxiv.org/abs/hep-ph/9805264)].

The [measurement instructions](./TST%20rate/README.md) specify how to run the
code. The [NN description](./neural_network_github.md) explains the sampling bias.

## 1. Lattice Hamiltonian

We adopt temporal gauge. Consider a periodic spatial lattice of length $L$
with $N_x$ sites and lattice spacing $a=L/N_x$. Let $\phi_j$ and $\pi_j$ denote
the complex scalar field and its conjugate momentum, and $A_j$ and $E_j$ the
spatial gauge field and its conjugate momentum. Site indices are periodic.
Introduce the link variable $U_j=e^{iaA_j}$. In dimensionless units, the AHM
Hamiltonian is

```math
\begin{aligned}
H=\sum_{j=0}^{N_x-1}\left[
\frac{|\pi_j|^2+g^2 E_j^2/2}{a}
+\frac{|\phi_{j+1}-U_j\phi_j|^2}{a}
+\frac{a}{4}(|\phi_j|^2-1)^2\right] \;.
\end{aligned}
\qquad\text{(1)}
```

The Gauss constraint is

```math
G_j=\frac{E_j-E_{j-1}}{a}
-2\mathrm{Im}(\pi_j\phi_j^*)=0 \;.
\qquad\text{(2)}
```

The field velocities are

```math
\begin{aligned}
v_{\phi,j}&=\frac{\pi_j}{a}, &
v_{A,j}&=\frac{g^2 E_j}{a} \;.
\end{aligned}
\qquad\text{(3)}
```

The default parameters are $T=0.1$, $L=12.5$, $N_x=256$ and $g^2=1$, where $g$
is the gauge coupling and temperature is measured in the same energy units as
$H$. During the Hamiltonian Monte Carlo (HMC) evolution segment, the time step
is $h=a/8$.

## 2. Chern–Simons vacuum

The static energy is the sum of the gradient and potential terms in Eq. (1).
GD lowers the static energy of a configuration. A CS vacuum basin consists of
configurations that flow to that vacuum under GD. The dividing surface is the
boundary between the basins.

The GD routine cools a copy of the configuration $X=\{\phi_j,A_j\}$ using
the fictitious time step $0.01$. At the stopping point, it evaluates the CS
vacuum number using

```math
N_{\rm CS}^{\rm vac.}(X)=
N_{\rm CS}(X)
+\frac{1}{2\pi}\sum_j
\mathrm{Arg}(\phi_j^*U_j^*\phi_{j+1}) \;,
\qquad\text{(4)}
```

where $\mathrm{Arg}$ denotes the principal phase in $(-\pi,\pi]$ and
$N_{\rm CS}(X)=a\sum_j A_j/(2\pi)$ uses continuously tracked gauge angles.
All fields in Eq. (4) are evaluated on the cooled configuration. In the rate
expressions below, $N_{\rm CS}^{\rm vac.}(X)$ denotes the vacuum number assigned
to the input configuration $X$ by this cooling procedure.

Full relaxation is costly, so the routine stops after the first GD update for
which the scalar modulus exceeds $0.3$ everywhere on the lattice. This finite
stopping rule must identify the intended vacuum basin reliably.

## 3. Constrained thermal velocities

At a fixed configuration $X$, draw independent zero-mean Gaussian momenta
with variances

```math
\mathrm{Var}(\Re\pi_j)
=\mathrm{Var}(\Im\pi_j)=\frac{Ta}{2},\qquad
\mathrm{Var}(E_j)=\frac{Ta}{g^2}.
\qquad\text{(5)}
```

Projecting this Gaussian onto the Gauss constraints $G_j=0$ with the kinetic
metric gives the constrained conditional Gaussian
[[4](https://arxiv.org/html/hep-ph/9603384#S8), Appendix A]. Equation (3) converts
these momenta into velocities. The projection correlates the momentum components;
the independent variances in Eq. (5) apply before projection.

For a coordinate probe $\epsilon v$, where $\epsilon$ is a *displacement guide*, the
Gaussian distribution and the linear projection give the temperature scaling

```math
\bar{v}_{T'}=\sqrt{\frac{T'}T}\,\bar{v}_T,\qquad
\epsilon(T')=\epsilon(T)\sqrt{\frac{T}{T'}}.
\qquad\text{(6)}
```

Here $T$ and $T^{\prime}$ are two temperatures, and $\bar v_T$ and
$\bar v_{T^{\prime}}$ denote corresponding RMS velocity components. At fixed
$X$, the full constrained Gaussian scales by the same factor. The second
relation therefore preserves the probe displacement distribution, provided
the model parameters are unchanged.

## 4. The rate and the flux

Draw an equilibrium configuration $X$. At that $X$, draw a fresh constrained
thermal velocity $v$ as described in Section 3 and construct the second endpoint:

```math
X_+=X+\epsilon v \;.
\qquad\text{(7)}
```

The endpoint $X_+$ is constructed by a tangent displacement using the
instantaneous physical velocity, rather than by integrating a real-time
trajectory. Cool the two endpoints separately and form

```math
\Delta N_\epsilon^{\rm vac.}=N_{\rm CS}^{\rm vac.}(X_+)-N_{\rm CS}^{\rm vac.}(X).
```

The TST rate per unit length is then

```math
\Gamma_{\rm TST}
=\lim_{\epsilon\to0^+}
\frac{\left\langle |\Delta N_\epsilon^{\rm vac.}|\right\rangle}
{L\epsilon} \,,
\qquad\text{(8)}
```

where the average is over thermal configurations $X$ and conditional thermal
velocities $v\mid X$. The coordinate distribution is obtained by integrating
over momenta subject to Gauss's constraint.

To estimate the limit in Eq. (8), the code evaluates the finite-$\epsilon$
expression at three displacement guides. At $T=0.1$ these are $0.06$, $0.04$
and $0.02$. At every retained configuration, it draws 16 independent velocities
and uses each at all three displacements. This reduces repeated GD work and
preserves useful correlations between displacement estimates.

## 5. Acceptance Hamiltonian

To improve sampling near the dividing surface, the NN assigns each
configuration a frozen score $\widehat s(X)$ between zero and one. With a
positive floor $\eta$, define the sampling multiplier $b(X)$, its logarithm
$W(X)$ and the biased coordinate distribution by

```math
b(X)=\eta+\widehat s(X),\qquad
W(X)=\log b(X),\qquad
dP_b(X)=\frac{b(X)}{\langle b\rangle_T}\,dP_T(X).
\qquad\text{(9)}
```

Here $P_T$ denotes the thermal coordinate distribution described in Section 4,
$P_b$ the biased distribution, and $\langle\cdot\rangle_T$ a thermal
average. The positive floor preserves support throughout the thermal ensemble.
High-score configurations occur more frequently in $P_b$. Section 6 explains
how the thermal rate is recovered from these biased samples.

The full HMC procedure [[3](https://doi.org/10.1016/0370-2693%2887%2991197-X)] is:

1. Initialize HMC chains with independently generated field configurations
   $X$ and independent random-number streams. Each chain starts from a small
   random perturbation of the zero-winding vacuum.
2. At a given $X$, draw thermal momenta $\pi_j$ and $E_j$
   and project them onto $G_j=0$, as described in Section 3.
3. Evolve the fields and momenta for a short, randomly chosen duration using
   the physical Hamiltonian $H$ in Eq. (1).
4. Accept or reject the proposed state $(X',\pi',E')$ using the biased Hamiltonian

```math
H^{\prime}(X',\pi',E')
=H(X',\pi',E')-T W(X')
=H(X',\pi',E')-T\log\!\left[\eta+\widehat s(X')\right].
\qquad\text{(10)}
```

The acceptance probability is

```math
P_{\rm acc}=\min\!\left\{1,\exp\left(-\frac{H'(X',\pi',E')-H'(X,\pi,E)}{T}\right)\right\} \;.
\qquad\text{(11)}
```

The starting momenta in Eq. (11) are those drawn and projected in step 2.
On rejection, retain the starting coordinates and count that iteration in the
chain; draw fresh momenta at the next iteration. The bias changes acceptance
without changing the evolution under $H$.

Repeat steps 2–4 for an initial thermalisation period, discarding those iterations
before beginning the rate measurement. The thermalisation period must be long
enough for the dependence on the initial configuration to decay.

The code uses a fourth-order operator-splitting integrator. Neglecting its small
energy error, Eq. (11) reduces to $\min\{1,e^{\Delta W}\}$, where
$\Delta W=W(X')-W(X)$. This is the implemented acceptance rule; the residual
energy error is monitored during the run.

## 6. Rate measurement

### 6.1. Measurement procedure

Run many independently initialized HMC chains as in Section 5. After discarding
the thermalisation period, continue each chain with the same acceptance Hamiltonian
$H^{\prime}$ and physical evolution under $H$. Select configurations at fixed intervals of HMC iterations.
If proposals are rejected, the retained configuration can appear at more than
one measurement point; count each occurrence.

For every retained configuration $X$:

1. Apply GD to a copy of $X$ using the step and stopping threshold in Section 2,
   and record $N_{\rm CS}^{\rm vac.}(X)$.
2. Draw $M=16$ fresh sets of thermal momenta, project each onto $G_j=0$, and
   obtain the velocities from Eq. (3). For each velocity, construct the three
   displaced configurations using Eq. (7), using $\epsilon=0.06$, $0.04$ and $0.02$ at
   $T=0.1$. At another temperature, scale the guides according to Eq. (6).
3. Apply the same GD prescription to each displaced copy. Subtract the vacuum
   number of $X$ to obtain $\Delta N_d^{\rm vac.}(\epsilon)$, where $d$
   labels the velocity draw.
4. Record $W(X)$ and the vacuum-number differences, including zero differences.

The same velocity draws are used at all three displacement guides, preserving
their correlations. Since acceptance with $H^{\prime}$ targets the biased distribution
$P_b$, the measured vacuum-number differences must be reweighted to recover
the thermal average in Eq. (8).

### 6.2. Reweighting and the finite-displacement rate

For an observable $O$, the biased measure in Eq. (9) gives

```math
\frac{\langle e^{-W}O\rangle_b}{\langle e^{-W}\rangle_b}
=\langle O\rangle_T.
\qquad\text{(12)}
```

The subscripts $b$ and $T$ denote averages in the ensembles defined by
$H^{\prime}$ and $H$, respectively. Equation (9) shows that multiplying by
$e^{-W(X)}=1/b(X)$ removes the configuration-dependent sampling enhancement;
the denominator in Eq. (12) cancels the remaining normalization. Since
$H^{\prime}-H=-TW(X)$ depends only on coordinates, the conditional thermal
momentum and velocity distributions at fixed $X$ are the same in both ensembles.

The [rate-measurement package](../Rate%20measurement/README.md) uses weights
$w(X)=\eta e^{-W(X)}=\eta/b(X)$. The constant factor $\eta$ cancels between
the numerator and denominator of the normalized average, giving the same
estimator as the inverse-bias weights in Eq. (12).

Let $Y_i(\epsilon)$ be the mean absolute CS vacuum-number change over the
$M=16$ probes at configuration $i$. The finite-$\epsilon$ rate estimator is

```math
\begin{aligned}
Y_i(\epsilon)&=\frac1M\sum_{d=1}^{M}|\Delta N_{i,d}^{\rm vac.}(\epsilon)|,\\
\widehat\Gamma_\epsilon
&=\frac{1}{L\epsilon}
\frac{\sum_i e^{-W(X_i)}Y_i(\epsilon)}
     {\sum_i e^{-W(X_i)}}.
\end{aligned}
\qquad\text{(13)}
```

The index $i$ runs over retained measurement
configurations from all independent chains: their weighted numerators and
denominators are pooled into the single ratio. As in Eq. (8), the rate is per
unit length and counts both crossing directions. GD supplies the physical
vacuum-number differences; the NN supplies only the sampling bias.

The ratio tends to the finite-$\epsilon$ thermal rate as the sample grows,
provided the chains sample $P_b$. At finite sample size it has statistical
error and can have finite-sample bias. No training or validation data enter
this estimator.

### 6.3. Extrapolation to zero displacement

To estimate the limit in Eq. (8), fit the three values from Eq. (13) at fixed
model parameters using their joint covariance from Section 6.4:

```math
\Gamma_\epsilon=\Gamma_{\rm TST}+c_2\epsilon^2.
\qquad\text{(14)}
```

Here $\Gamma_\epsilon$ is the thermal rate at finite displacement guide
$\epsilon$, estimated by Eq. (13), and $c_2$ is a fitted coefficient. The
intercept estimates $\Gamma_{\rm TST}$. This quadratic dependence is a fitting
ansatz, not a proven convergence law.

### 6.4. Statistical errors and measurement checks

Statistical errors are inferred from the measurement chains themselves.
For $C$ independent chains, omit chain $c$ and recompute the full ratio in
Eq. (13), removing that chain from both numerator and denominator at all three
displacements. Denote the resulting rate vector by
$\widehat{\boldsymbol\Gamma}_{(-c)}$. Its jackknife covariance is

```math
\widehat\Sigma=\frac{C-1}{C}\sum_{c=1}^{C}
\left(\widehat{\boldsymbol\Gamma}_{(-c)}-
\overline{\boldsymbol\Gamma}_{(-)}\right)
\left(\widehat{\boldsymbol\Gamma}_{(-c)}-
\overline{\boldsymbol\Gamma}_{(-)}\right)^{\mathsf T} \,,
\qquad\text{(15)}
```

where $\overline{\boldsymbol\Gamma}_{(-)}$ is the mean over the $C$
leave-one-chain rate vectors, each with three displacement components. The
square roots of the diagonal entries of $\widehat\Sigma$ are statistical
standard errors. Omitting whole chains retains correlations within a chain,
the fluctuating weight normalization and
the common probe directions across displacements. Individual probes and
successive configurations are not treated as independent chains.

For the zero-displacement error, each omitted-chain sample recomputes the
covariance and repeats the fit in Eq. (14). Apply the scalar version of
Eq. (15) to the resulting intercepts. If the covariance cannot be stably inverted
or a required refit fails, the code withholds the extrapolated rate and its
error while retaining the
finite-displacement estimates.

Chronological blocking, early/late comparisons and chain-to-chain diagnostics
also use measurement records only. A positive bias floor ensures support in
principle, but neither it nor a small observed error proves adequate exploration.

Numerical inference and readout checks have been performed. Adequate mixing,
an optimal thermalisation period and full probability calibration are not
established. Reported chain errors are statistical; they do not quantify bias
from incomplete equilibration or sampling, finite cooling, lattice spacing,
finite volume, integration error or the extrapolation ansatz.

## References

1. M. Barroso Mancha and G. D. Moore, *The Sphaleron Rate from 4D Euclidean Lattices*, JHEP **01** (2023) 155,
   [arXiv:2210.05507](https://arxiv.org/abs/2210.05507).
2. G. D. Moore, *Measuring the Broken Phase Sphaleron Rate Nonperturbatively*,
   Phys. Rev. D **59** (1999) 014503,
   [arXiv:hep-ph/9805264](https://arxiv.org/abs/hep-ph/9805264).
3. S. Duane, A. D. Kennedy, B. J. Pendleton and D. Roweth, *Hybrid Monte Carlo*,
   Phys. Lett. B **195** (1987) 216–222,
   [doi:10.1016/0370-2693(87)91197-X](https://doi.org/10.1016/0370-2693%2887%2991197-X).
4. G. D. Moore, *Motion of Chern-Simons Number at High Temperatures under a Chemical Potential*, Nucl. Phys. B **480** (1996) 657–688, Appendix A,
   [arXiv:hep-ph/9603384](https://arxiv.org/abs/hep-ph/9603384).
