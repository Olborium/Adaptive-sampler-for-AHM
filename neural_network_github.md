<!-- Generated from neural_network.md by auxiliary/build_github_markdown.py. Edit the original and regenerate this edition. -->

# Neural-network bias for TST sphaleron sampling

We use a neural network (NN) to improve thermal sampling near the dividing
surface between Chern–Simons (CS) vacuum basins in the classical
$(1+1)$-dimensional Abelian Higgs model. The NN assigns a score to a static
field configuration. This score enters the acceptance Hamiltonian of the
Hamiltonian Monte Carlo (HMC) sampler. Physical crossings are measured by
gradient descent (GD) and reweighted as described in [physics.md](./physics_github.md).

Gauge-equivariant lattice networks and sampling methods are discussed in
[[1](https://arxiv.org/abs/2012.12901), [2](https://arxiv.org/abs/2207.08945)],
and translation-equivariant lattice networks in
[[3](https://arxiv.org/abs/2103.14686)]. The feature representation, layer sizes,
displacement target and bias specified below are our implementation choices.

This document describes the frozen large-box model supplied with the
[rate-measurement package](../Rate%20measurement/README.md). Its implementation
is [network.cpp](../Rate%20measurement/network.cpp), with declarations in
[network.h](../Rate%20measurement/network.h) and coefficients in
[weights/model.txt](../Rate%20measurement/weights/model.txt). The physical
notation follows [physics.md](./physics_github.md); numerical settings here refer
to the current large-box package. Detailed training and model selection are
described separately in [neural_network_training.md](./neural_network_training.md).

## 1. Conditional crossing probability

We use the fields and conventions of Section 1 of [physics.md](./physics_github.md).
A configuration is $X=\{\phi_j,A_j\}$ on a periodic lattice with spacing
$a=L/N_x$ and links $U_j=e^{iaA_j}$. The supplied weights were trained at
$T=0.1$, $L=50$,
$N_x=1024$, $g^2=1$ and displacement guide $\epsilon_0=0.02$. The temperature is adjustable; other parameters are fixed.

At fixed $X$, draw a constrained thermal velocity $v$ as in Section 3 of [physics.md](./physics_github.md) and construct $X_+=X+\epsilon v$. The quantity to be predicted is

```math
s_{\epsilon}(X)=\Pr_{v\mid X}\!\left[
N_{\rm CS}^{\rm vac.}(X+\epsilon v)\ne N_{\rm CS}^{\rm vac.}(X)
\right].
\qquad\text{(1)}
```

Here $\Pr$ denotes probability over velocity draws at the specified $X$.
The vacuum numbers are assigned by the GD prescription in Section 2 of [physics.md](./physics_github.md). Equation (1) measures proximity to the dividing surface.
The NN approximates this probability by $\widehat s_\theta(X)$, where $\theta$
denotes its learned parameters.

## 2. NN structure

The NN represents each site by eight complex *feature channels*. These are
learned functions of the input fields. They are processed by nine blocks, followed by spatial averaging and maximization, and a final network that converts the resulting real quantities into a crossing score.

```mermaid
flowchart LR
    X["Input: complex scalar and real gauge potential at every site"]
    I["Form links and 8 complex scalar features per site"]
    B["Nine blocks: transport, linear mixing, nonlinear gate, residual update"]
    G["64 gauge-invariant real products per site"]
    P["Spatial means and maxima plus 2 holonomy components: 130 numbers"]
    H["Output network: 130 to 16 with SiLU, then 16 to 1"]
    S["Sigmoid: crossing score"]
    X --> I --> B --> G --> P --> H --> S
```

### 2.1. Input features

At site $j=1,...,N_x$, the input is $(\Re\phi_j,\Im\phi_j,A_j)$. The initial features are

```math
h^{(0)}_{j,c}=b_c\frac{\phi_j}{\rho_{\rm rms}},
\qquad c=1,\ldots,8,
\qquad U_j=e^{iaA_j}.
\qquad\text{(2)}
```

Here $b_c$ are eight learned complex coefficients and $\rho_{\rm rms}=0.9155095461685617$ is the fixed normalization coefficient.

### 2.2. Gauge-covariant blocks

Each block transforms the full feature matrix $h_{j,c}$, applying the same
operation at every site. Write $\mathbf h_j=(h_{j,1},\ldots,h_{j,8})^{\mathsf T}$ for
the eight-component vector at site $j$. Eight-component vectors are denoted
by bold symbols; their individual components, such as $h_{j,c}$, are not bold.
The weights are shared across sites
within a block; different blocks have different weights. For a block with
offset $r$, the operations are:

1. **Parallel transport.** Multiply the features at sites $j+r$ and $j-r$ by
   the link products along their paths to $j$:

   ```math
   P_{j\leftarrow j+r}=\prod_{q=0}^{r-1}U_{j+q}^{*},\qquad
   P_{j\leftarrow j-r}=\prod_{q=1}^{r}U_{j-q}.
   \qquad\text{(3)}
   ```

   The transported vectors are $P_{j\leftarrow j+r}\mathbf h_{j+r}$ and
   $P_{j\leftarrow j-r}\mathbf h_{j-r}$.

2. **Linear mixing.** Combine the local and transported features:

   ```math
   \mathbf z_j=C_0\mathbf h_j+C_+P_{j\leftarrow j+r}\mathbf h_{j+r}
                   +C_-P_{j\leftarrow j-r}\mathbf h_{j-r}.
   \qquad\text{(4)}
   ```

   Each of $C_0,C_+,C_-$ is a learned complex $8\times8$ matrix. Every output
   channel can therefore use all eight channels from each of the three sites.
   The vector $\mathbf z_j$ has components $z_{j,c'}$, where $c'=1,\ldots,8$
   labels the output channel.

3. **Invariant products.** Construct a real vector from the mixed features:

   ```math
   \mathcal G(\mathbf z)=
   \left(\{|z_c|^2\}_{c=1}^{8},
   \{\Re(z_c^*z_d),\Im(z_c^*z_d)\}_{c<d}\right).
   \qquad\text{(5)}
   ```

   There are eight squared magnitudes and two real entries for each of 28
   channel pairs, giving 64 real numbers. A common gauge phase cancels from
   each product. This operation supplies the gate inputs; the complex vector
   $\mathbf z_j$ is retained for step 5.

4. **Compute the gate.** Map the invariant products to eight real coefficients
   that control the contribution of the mixed channels:

   ```math
   \mathbf g_j=2\sigma\!\left[B_2\mathrm{SiLU}
          (B_1\mathcal G(\mathbf z_j)+\beta_1)+\boldsymbol{\beta}_2\right].
   \qquad\text{(6)}
   ```

   Here $B_1$ and $B_2$ are real matrices of sizes $16\times64$ and
   $8\times16$; $\beta_1$ and $\boldsymbol{\beta}_2$ are real bias vectors with 16 and
   8 entries. The activation functions act on each component of the entry vector; they are defined as

   ```math
   \sigma(x)=\frac1{1+e^{-x}},\qquad
   \mathrm{SiLU}(x)=x\sigma(x).
   \qquad\text{(7)}
   ```

5. **Multiply by the gate.** Form the feature increment by multiplying each
   mixed channel by its gate coefficient and the fixed factor $1/3$:

   ```math
   \delta\mathbf h_j=\frac13\,\mathbf g_j\odot\mathbf z_j.
   \qquad\text{(8)}
   ```

   The symbol $\odot$ denotes multiplication channel by channel. The
   increment has eight complex components and transforms with the gauge
   phase at site $j$.

6. **Add the increment.** Add this change to the block's original input:

   ```math
   \mathbf h_j^{\rm out}=\mathbf h_j^{\rm in}+\delta\mathbf h_j.
   \qquad\text{(9)}
   ```

   This addition is the *residual connection*. It lets the block learn a
   change to its input features. The resulting matrix has the same dimensions
   as the input and is passed to the next block.

All site updates use the block's input matrix; a newly computed output at one
site is not used to update another site within the same block.

### 2.3. Invariant output

After the ninth block, form $q_j=\mathcal G(\mathbf h_j^{(9)})$. For each of its 64
components, take the mean and maximum over all sites. Add the real and
imaginary parts of the full-circle link product:

```math
\begin{aligned}
\mu_b&=\frac1{N_x}\sum_jq_{j,b},&
m_b&=\max_jq_{j,b},&
\Omega&=\prod_jU_j,\\
u&=(\mu_1,\ldots,\mu_{64},m_1,\ldots,m_{64},\Re\Omega,\Im\Omega).
\end{aligned}
\qquad\text{(10)}
```

The component index is $b=1,\ldots,64$. The resulting vector $u$ has 130 real
entries. The means describe spatially extended patterns; maxima retain strong
localized features. The holonomy $\Omega$ contains gauge information over
the periodic lattice. All entries are gauge and translation invariant.

The output network maps $u$ to 16 real numbers and then to one scalar $\ell$,
called the logit:

```math
t=\mathrm{SiLU}(Du+\beta),\qquad
\ell=d^{\mathsf T}t+\beta_0,\qquad
\widehat s_\theta(X)=\sigma(\ell).
\qquad\text{(11)}
```

The matrix $D$ is $16\times130$, the vectors $t,d,\beta$ have 16 entries, and
$\beta_0$ is a real scalar. The matrices, weights and biases are learned;
the activation functions are fixed. The complete model has 16,169 real
parameters, all frozen during measurement; Appendix A gives the count and
implementation correspondence.

### 2.4. Spatial range

The offsets $r$ in Eq. (3) are $1,2,4,8,16,32,64,128,N_x$ for the nine
successive blocks. Only the first block uses nearest neighbours. Each later
block combines feature vectors that already depend on surrounding sites.
After eight blocks, $\mathbf h_j^{(8)}$ can depend on scalar fields up to
$1+2+\cdots+128=255$ sites away in either direction. At the lattice
spacing $L/N_x\approx 0.05$, this is a physical distance of approximately $12.5$.

In the ninth block, periodicity identifies both endpoints $j\pm N_x$ with
$j$. The transporters in Eq. (3) become $\Omega^*$ and $\Omega$, where
$\Omega$ is defined in Eq. (10). This block combines $\mathbf h_j^{(8)}$
with its transported copies and thus includes the gauge holonomy of the
entire lattice. It does not extend the range of scalar sites entering that
vector. The spatial means and maxima in Eq. (10) subsequently combine the
features from all sites into $u$.

## 3. Gauge and translation symmetries

The vectors $\mathbf h_j$ and $\mathbf z_j$ transform under a gauge rotation
with the same phase as $\phi_j$. Parallel transport gives the neighbouring
vectors the phase of the receiving site, so all three terms in Eq. (4)
transform alike. The products in Eq. (5) cancel this phase. Consequently,
the gate $\mathbf g_j$ is invariant, while $\delta\mathbf h_j$ and
$\mathbf h_j^{\rm out}$ transform like the input vector.

Translation equivariance follows from using the same function at every site
with the same relative offsets and periodic boundaries. Translating the input
translates the entire feature matrix. For example, a calculation using sites
$(j-r,j,j+r)$ is shifted to the translated sites with the same weights.
The spatial means $\mu_b$, maxima $m_b$ and holonomy $\Omega$ are unchanged
by that shift, making $u$ and the final score translation invariant.

## 4. Use in sampling

The same frozen score $\widehat s(X)=\widehat s_\theta(X)$ is used for all
three displacement guides. Temperature is not an NN input: changing it
changes the thermal ensemble and velocities without changing
the learned weights. The NN score need not equal the true crossing probability: reweighting removes the bias actually used in sampling. Reliable averages still require adequate exploration of the biased ensemble. Training and validation are described in
[neural_network_training.md](./neural_network_training.md); the sampling
procedure, reweighting and rate measurement are described in Sections 5–6
of [physics.md](./physics_github.md).

## Appendix A. Parameter count and implementation

| Component | Dimensions | Real coefficients |
|---|---|---:|
| Initial features, Eq. (2) | 8 complex coefficients | 16 |
| Mixing in one block | 3 complex $8\times8$ matrices | 384 |
| Gate in one block | $64\to16\to8$, including real biases | 1,176 |
| Nine complete blocks | $9\times1{,}560$ | 14,040 |
| Spatial means, maxima and holonomy, Eq. (10) | 130 invariant real outputs | 0 |
| Output network, Eq. (11) | $130\to16\to1$, including biases | 2,113 |
| **Total** | | **16,169** |

The mixing and gate rows detail one block; they are already included in the
nine-block total. All 16,169 coefficients are fixed during inference.
In [network.cpp](../Rate%20measurement/network.cpp), `gram` constructs the
64 invariant products in Eq. (5). `CrossingNetwork::logit` constructs the
initial features, applies the nine blocks, forms $u$ from the spatial means,
maxima and holonomy, and evaluates $\ell$ in Eq. (11). Applying
`CrossingNetwork::sigmoid` to $\ell$ gives $\widehat s_\theta(X)$.
The calculation uses double precision and has no stochastic layers.

The supplied native weight header is `AHM_NN_EMBED_V1`; it stores $N_x$,
$L$, the fixed $\rho_{\rm rms}$ and the coefficient count before the weights.
The coefficient order follows the initial coefficients $b_c$, the mixing
matrices and gate arrays of each block, then the output-network arrays. The measurement driver
loads these weights directly and checks the physical geometry. Use this
inference implementation together with its supplied weight file.

## References

1. M. Favoni, A. Ipp, D. I. Müller and D. Schuh, *Lattice Gauge Equivariant Convolutional Neural Networks*, Phys. Rev. Lett. **128** (2022) 032003,
   [arXiv:2012.12901](https://arxiv.org/abs/2012.12901).
2. R. Abbott et al., *Gauge-equivariant flow models for sampling in lattice field theories with pseudofermions*, Phys. Rev. D **106** (2022) 074506,
   [arXiv:2207.08945](https://arxiv.org/abs/2207.08945).
3. S. Bulusu, M. Favoni, A. Ipp, D. I. Müller and D. Schuh,
   *Generalization capabilities of translationally equivariant neural networks*,
   Phys. Rev. D **104** (2021) 074504,
   [arXiv:2103.14686](https://arxiv.org/abs/2103.14686).
