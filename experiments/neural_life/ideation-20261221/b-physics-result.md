# N64 reaction–diffusion and continuous-physics candidates

## Evidence and cost convention

Public primary papers, project pages, and open implementations were used; no private or local data appeared in the searches. **Source facts** are distinguished below from **my N64 assessment and cost estimates**. These are not measured N64 timings.

An “op” means one scalar integer add/subtract/compare/shift or 16-bit multiply. Costs assume `N=123,000` cells and one full update per frame; `A` is the agent count. A dense RSP instruction can perform the same operation on eight lanes, so ideal arithmetic instruction count is roughly ops/8, before loads, shuffles, branches, and DMA. The [SGI RSP guide](https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf) documents eight 16-bit lanes, 48-bit accumulators, and 4 KiB IMEM/DMEM. Thus regular grids fit tiled RSP execution; arbitrary scatter/gather suits the CPU better.

No reduced-order model or skipped cells are assumed. Fixed-point quantization, LUTs, kernel truncation, and active-region skipping require explicit owner approval when they alter the published rule; any active-set optimization must be exact and include halos.

## Source-backed findings and limits

| Model | What the sources establish; limits for this use |
|---|---|
| Gray-Scott / Turing | Pearson reports spots that grow and divide, overcrowding collapse, and dynamic patterns ([arXiv:patt-sol/9304003](https://arxiv.org/abs/patt-sol/9304003), [Science DOI](https://doi.org/10.1126/science.261.5118.189)). The [MIT project page](https://groups.csail.mit.edu/mac/projects/amorphous/GrayScott) gives local two-species reactions and diffusion. Turing’s [1952 paper](https://doi.org/10.1098/rstb.1952.0012) supplies the reaction–diffusion instability. Limits: parameter-sensitive behavior, multiple steps, and no N64 performance evidence. |
| Multi-scale Turing | McCabe’s [2010 art paper](http://www.archive.bridgesmathart.org/2010/bridges2010-387.pdf) describes one-field small/large neighborhood averages and scale switching based on local variation. It is an artistic discrete rule, not validation of a physical multiscale PDE. |
| Swift–Hohenberg / Cahn–Hilliard | Swift and Hohenberg’s [1977 paper](https://doi.org/10.1103/PhysRevA.15.319) concerns convection near instability; the [Chebfun implementation](https://www.chebfun.org/examples/pde/SwiftHohenberg.html) shows the squared-Laplacian/biharmonic form. Cahn and Hilliard’s [1958 paper](https://doi.org/10.1063/1.1744102) introduces gradient energy for nonuniform phases. Limits: higher-order spatial operations and demanding fixed-point scaling, not tiny two-field RD updates. |
| Excitable media | Barkley’s [1991 paper](https://doi.org/10.1016/0167-2789(91)90194-E) presents a fast two-variable model for waves in excitable media; [spiral-wave dynamics](https://doi.org/10.1103/PhysRevA.42.2489) is also reported. Limit: timescale separation can make fixed-point time stepping delicate. |
| Physarum agents | Jones’s [2010 paper](https://doi.org/10.1162/artl.2010.16.2.16202) reports particle-like chemotactic agents forming transport networks, spots, labyrinths, and networks that repair damage. Limit: agent/neighbor bookkeeping and a separate trail field; no N64 benchmark is supplied. |
| Lenia / Particle Lenia | Chan reports continuous-CA lifeforms with self-propulsion and self-organization ([arXiv:1812.05433](https://arxiv.org/abs/1812.05433)). Mordvintsev et al.’s [Particle Lenia project page](https://google-research.github.io/self-organising-systems/particle-lenia) gives particle positions, Gaussian kernels, growth, repulsion, and mass conservation. Limits: pairwise interactions, square roots/exponentials, and grid/particle-resolution sensitivity. The project page does not provide a released arXiv ID here. |
| Boids / LBM | Reynolds’s [1987 boids paper](https://doi.org/10.1145/37401.37406) describes local collision avoidance, velocity matching, and flock centering, with naive O(N²) work. Chen et al.’s [1992 lattice-Boltzmann paper](https://doi.org/10.1103/PhysRevA.45.R5339) concerns recovery of Navier–Stokes behavior. Limits: neighbor acceleration for boids; multiple distribution arrays and streaming for LBM. |

**My fixed-point/SIMD/sparse assessment:** Gray-Scott, Turing, and Barkley are the best dense RSP candidates. Physarum is sparse in agents but not automatically in its trail grid. Boids and Particle Lenia are sparse only with exact neighbor structures; Particle Lenia’s Gaussian kernel has infinite support, so a finite neighbor cutoff is an approximation. SH, CH, and LBM are poor first choices for tiny compute.

## Ranked candidates

1. **Physarum transport networks (Jones 2010).** *What:* mobile agents sense/deposit a trail while the full trail field diffuses. *Why it looks good:* branching networks grow, move, compete, and repair; this directly targets emergent structure rather than blur. *Cost:* about **30 ops/trail cell + 180 ops/agent**, hence **3.7M + 180A ops/frame**. *Fit:* trail updates on tiled RSP; agent sensing and spatial bookkeeping on CPU; naturally sparse agents. *Risk:* coupling, stochastic reproducibility, and neighbor-list overhead; use full-grid trail updates unless an exact active halo is proven.

2. **Gray-Scott reaction–diffusion.** *What:* the complete two-species `UV²`, feed/kill, and diffusion update. *Why it looks good:* growing/dividing spots, colliding waves, and parameter-dependent transformations provide organic high-resolution structure. *Cost:* about **90 ops/cell**, or **11.1M ops/frame**. *Fit:* two 16-bit fields and regular stencils are strong RSP/SIMD candidates; CPU handles parameters and display. *Risk:* narrow parameter regions, fixed-point stability, and many iterations to develop structure.

3. **Barkley excitable medium.** *What:* the full activator/inhibitor reaction–diffusion update supporting propagating waves and spiral dynamics. *Why it looks good:* moving fronts, rotating spirals, and wave collisions give continuous, animated structure at intrinsic grid resolution. *Cost:* about **70 ops/cell**, or **8.6M ops/frame**. *Fit:* dense tiled RSP; CPU for species/parameter control. *Risk:* stiffness from timescale separation and fixed-point error; wavefront skipping is not assumed.

4. **Two-scale McCabe/Turing field.** *What:* the published small/large neighborhood rule, evaluated in full with exact separable box averages. *Why it looks good:* nested spots and filament-like detail can raise intrinsic structural complexity without cosmetic filtering. *Cost:* about **180 ops/cell**, or **22.1M ops/frame**. *Fit:* regular convolution suits RSP, but large-kernel loads and scale-selection branches favor CPU assistance. *Risk:* highest memory bandwidth, aliasing, and the source is art rather than a physical multiscale model.

5. **Swift–Hohenberg pattern field.** *What:* the complete scalar order-parameter update with its biharmonic term and cubic saturation. *Why it looks good:* rolls, spots, defects, and pattern selection offer a different physical aesthetic. *Cost:* about **100 ops/cell**, or **12.3M ops/frame**. *Fit:* regular RSP lanes are possible, but wide intermediates and the larger stencil reduce the advantage. *Risk:* precision/time-step sensitivity and weaker growth/repair behavior than the top three.

Particle Lenia, Cahn–Hilliard, LBM, and boids are not shortlisted under the no-approximation constraint: their numerical kernels, higher-order/multi-distribution state, or neighbor requirements need separate validation.

Author: nano/localai (physics lane), session ses_d65d18df2ffexXCi7ouhi8FDuz
