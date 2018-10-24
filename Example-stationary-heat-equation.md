This is a rather lengthy example on how to solve the stationary heat equation with dune-gdt.

# The stationary heat equation

We consider the stationary heat equation in a domain ![\Omega \subset \mathbb{R}^d](https://latex.codecogs.com/gif.latex?\Omega&space;\subset&space;\mathbb{R}^d), for ![d = 1, 2, 3](https://latex.codecogs.com/gif.latex?d&space;=&space;1,&space;2,&space;3) with the boundary partitioned into a nontrivial Dirichlet boundary `\Gamma_D \subseteq \partial\Omega`, `\Gamma_D \neq \emptyset` and a Neumann boundary `\Ganna_N \subset \partial\Omega`, such that `\Gamma_D \cap \Gamma_N = \emptyset` and `\Gamma_D \cup \Gamma_N = \partial\Omega`, that is:

given

* a diffusion tensor `\kappa \in L^\infty(\Omega)^{d \times d}`,
* a force `f \in L^2(\Omega)`
* Dirichlet boundary values `g_D \in H^{1/2}(\Gamma_D)` and
* Neumann boundary values `g_N \in H^{1/2}(\Gamma_N)`

find `u \in H^1(\Omega)`, such that

```
- \nabla\cdot ( \kappa \nabla u ) = f  in \Omega
                                u = g_D on \Gamma_D
        (\kappa \nabla u) \cdot n = g_N on \Gamma_N
```

in a weak sense, where `n \in \R^d` denotes the unit outer normal on `\partial\Omega`.

# Variational formulation

We define

* the bilinear form `b: H^1(\Omega) \times H^1(\Omega) -> \R`,
* the functional `l_f: H^1(\Omega) -> \R` and
* the functional `l_{g_N}: H^1(\Omega) -> \R`

by

```
b(u, v) := \int_\Omega     (\kappa \nabla u) \nabla v \dx
l_f(v)  := \int_\Omega     f v \dx
l_{g_N} := \int_{\Gamma_N} g_N v \ds
```

respectively.