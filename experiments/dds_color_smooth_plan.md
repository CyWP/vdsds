# Plan: DDS with frozen color + periodic VD-deformation smoothing

Branch: `feature/dds-color-smooth` (off main @ a8329b3).

Two experiment arms on top of the run6/best_vd phased recipe (view-dependent
prompts throughout, per the standing rule).

## Arm 1 — `dds_color`: DDS loss with frozen color on both sides

Hypothesis: pairing the colored, frozen-texture model with color references
makes the paired DDS score difference geometry-driven instead of
color-mismatch-driven (previous runs rendered the untextured gray `mesh`).

Setup (config-only; no code changes):
- `--model.name vertextured_mesh --path.model ~/3D/models/vdsds/cow_subdiv.glb`
  (texture bakes correctly since the glb UV un-flip fix; texture is not a
  parameter, so it is frozen with `optim.train_model: false`).
- Constraints: `cow_dds_constraints_natural_images.json` with two edits:
  - zebu/dachshund entries: point at the `.rmbg.png` variants (alpha
    silhouette) instead of the raw `.jpg`s, so the reference branch has the
    same subject-over-background structure as the render branch.
  - "Angry cow" entry has `view: null`; DDS ignores it (kept for other
    losses / future capture).
- DDS render branch stays viewer-matched (half-Lambert, camera light) —
  decision: keep consistent with previous runs.
- Everything else (draw bank, t_max, border crop, per-view VD conditioning
  via `constraint_cond_embed`) is unchanged from the existing DDS loss.

Open parameter: the DDS loss weight / schedule from the previous DDS runs
(saved configs all show `constraint_sds: 0.0`; the working value needs to
come from the user). Proposal: reuse the run6 phased schedule verbatim and
add `loss.constraint_sds` at the previous runs' weight.

## Arm 2 — `smooth_proj`: periodic Taubin smoothing of the VD deformation

The VD deformation has no single mesh to smooth: `deformed(camera)` is a
per-direction Poisson solve of the view-conditioned per-face jacobian field
(`J_deform.weights`: F x N x 9, spherical-Gaussian interpolation over view
directions). Smoothing therefore happens as a **projection in deformation
space** (user-specified): sample M meshes around the sphere, Taubin-smooth
them, and fit the deformation to the smoothed meshes by gradient descent.

Projection step, every `loss.smooth_every` epochs (0 = off), after the
optimizer step:
1. Sample M = `loss.smooth_meshes` (16) view directions on the sphere
   (Fibonacci; filtered to the active `deform_range` gate when one is set).
2. `deformed(cam_m)` for each -> M meshes (M Poisson solves).
3. Taubin-smooth each mesh in place: K = `smooth_taubin_steps` (5) cotan
   lambda|mu iterations (`Mesh.taubin_smooth`, lam 0.5, k 0.1 -- the
   pass-band pair avoids the volume shrinkage of pure Laplacian steps).
4. Fit: L = `smooth_fit_loops` (10) Adam loops over `J_deform.weights`
   only (lr `smooth_fit_lr`), minimizing the mean per-vertex squared
   distance between the deformed meshes and their smoothed targets.
   Gradients flow through the differentiable Poisson solve, as in
   training itself.
5. The outer optimizer's Adam moments for the weights are cleared
   (`smooth_reset_optim`); a near-zero pre-fit residual skips the fit
   entirely (Adam's normalized steps would wander on a ~zero gradient).

Config keys (all under `loss.`): `smooth_every`, `smooth_meshes`,
`smooth_taubin_steps`, `smooth_taubin_lambda`, `smooth_taubin_k`,
`smooth_fit_loops`, `smooth_fit_lr`, `smooth_reset_optim`.

Diagnostics logged per event:
- `smooth_residual`: mean squared per-vertex distance between the deformed
  meshes and their smoothed targets before the fit.
- `smooth_fit`: the same after the fit loops.

Cost: ~2M Poisson solves per event (seconds); negligible at N >= 100.

Validation (tests/test_smoothing.py):
- Taubin on the Mesh class: in-place/copy semantics, Laplacian energy
  reduction, volume shrinkage smaller than pure positive smoothing,
  parameter validation.
- Camera helper: `_camera_at_direction` places the camera exactly along
  the requested direction (Quaternion.rotate_vector applies the
  conjugate rotation; the helper compensates).
- End to end: with perturbed deformation weights, the projection's fit
  loops reduce the residual (measured ~5x on a small sphere).

Implementation: `Mesh.taubin_smooth` (+ `_camera_at_direction`,
`_fibonacci_directions` helpers), `TrainModelSDS.smooth_projection` +
`_smooth_hook` wired into `run()` after the optimizer step; no changes to
the deformation classes. Also fixed a latent crash in
`SphericalGaussianBasis._distance_optim` for `equi_optim_steps: 0`.

## Run order

1. Implement arm 2 code + tests; smoke test (short, local).
2. Prep arm 1 constraint json + config; needs the DDS weight from the user.
3. Launch runs only on explicit confirmation (standing rule).
