Note: this example requires the new [refactor-space-interface branch](https://github.com/dune-community/dune-gdt/tree/refactor-space-interface).

Say we have some grid, some space and some (scalar) discrete function `u`

```c++
#include <dune/xt/la/container.hh>
#include <dune/xt/grid/grids.hh>
#include <dune/xt/grid/gridprovider.hh>

#include <dune/gdt/discretefunction/default.hh>
#include <dune/gdt/spaces/l2/discontinuous-lagrange.hh>

// ...

auto grid = XT::Grid::make_cube_grid<YASP_2D_EQUIDISTANT_OFFSET>(0, 1, 4);
auto grid_view = grid.leaf_view();
auto space = make_discontinuous_lagrange_space<1>(grid_view, 0);
auto u = make_discrete_function<XT::LA::CommonDenseVector<double>>(space);

// solve some PDE
// ...
```

and say `u` contains the solution to a PDE over a computational domain `\Omega` (modelled by `grid_view`) and we want to compute some quantity of interest of, say the `L^p`-norm of `u`, as in

```
|| u ||_{L^p}^p := \int_\Omega |u|^p
```

## One way to achieve this is the following:

```c++
// additional includes
#include <cmath>

#include <dune/xt/grid/type_traits.hh>

#include <dune/gdt/functionals/localizable-functional.hh>
#include <dune/gdt/local/functionals/integrals.hh>

// additional code
using E = XT::Grid::extract_entity_t<decltype(grid_view)>;
auto l_3_functional = make_localizable_functional(grid_view, u);
l_3_functional.append(LocalElementIntegralFunctional<E>(
    /*local_integrand_order=*/[](const auto& local_u, const auto& /*param*/) { return local_u.order() * 3; },
    /*local_integrand_evaluation=*/[](
        const auto& local_u,
        const auto& local_x,
        auto& local_result,
        const auto& /*param*/) { local_result[0] += std::pow(std::abs(local_u.evaluate_set(local_x).at(0)), 3); }));
l_3_functional.assemble(/*thread_parallel=*/true);

const double QoI = std::cbrt(l_3_functional.result());
```

## Without our 