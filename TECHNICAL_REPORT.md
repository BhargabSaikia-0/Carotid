# Technical audit | Carotid-main

## Decision

The corrected project is suitable for engineering tests and expert review of a new data mapping. It has no evidence of clinical accuracy or superiority. Do not interpret the synthetic log as an estimate of carotid performance. Neither downloaded release nor CAIN was in the supplied archive. This limits the audit to software, documented metadata and synthetic behavior.

Original ZIP SHA-256 CE309310C8E5509D0BE06FD1AA7E36D4A76B168B63FB67C4CB660D54D03D4BED. SOURCE_INVENTORY.tsv records the 26 original files, line counts, hashes and Python definition or notebook cell inventories. Analysis included static inspection of entry points, numerical code, configuration and UI paths. The original web workflow was not run on patient data. No original trained model was supplied.

## Audit by component

| Original files | Finding | Change |
|---|---|---|
| README.md, DATASET_NOTES.md | Aspirations differed from executable behavior. | Documented the tested protocol and explicit verification gates. |
| requirements.txt, configs/experiment.yaml | Loose versions and descriptive YAML unused by the trainer. | Pinned target environment and consumed configuration. Local test environment differs as noted below. |
| data/templates/README.md and both template CSVs | Missing annotation and modality provenance. Optional spacing could overwrite NIfTI geometry. | Require release, expert, manual US and task-specific fields. |
| src/io.py, datasets.py, preprocess.py | Shape alone accepted shifted volumes. Automatic ID 1, rounding and guessed polygons could create wrong targets. Unknown spacing became 1 mm. | Explicit verified IDs, affine checks, native grids, validated far-wall traces, ignored columns, separate units. |
| scripts/make_splits.py | Existing splits bypassed leakage checks. Numeric CSV parsing could alter identifiers. | String identifiers, duplicate checks, seeded subject assignment, complete partition validation. |
| scripts/inspect_dataset.py | First 20 rows by default. Smallest axis assumed. | Check every row, log affine and IDs, draw overlays, record native axis 2 index, return failure on error. |
| src/models.py | Correct skip matching and output crop for ordinary sizes. A small input could leave InstanceNorm one spatial sample. | Retained four residual scales and affine InstanceNorm. Pad each axis to at least 32 and a multiple of 16, crop logits back. This increases memory for small inputs. |
| train.py, src/engine.py | An explicit learning rate could be replaced. Last-epoch-only threshold search, inconsistent validation subsets, no complete resume and unseeded initialization. | Fixed binary argmax, full validation each epoch, subject-weighted model selection, seeded patch training, checkpoint and scheduler state. |
| compare.py | Baseline used flip averaging while CGBPE ran an independent single-view pass. Global component filtering could change unselected labels. | Same prediction routine for every arm. No TTA or component removal. Compare only the signed test partition. |
| src/refinement.py | Gaussian mixing was called TV. Fixed band, whole-image diffusion plus sharpening and differing blend rules confused attribution. | Explicit Gaussian comparator, adaptive physical band, masked finite differences and exact local replacement. |
| src/metrics.py | Pooled HD95, fixed mm name and no defined surface score for misses. | Declared directional convention, unit strata, explicit missingness and paired summaries. |
| app.py, ui/index.html, ui/app.js, ui/styles.css | MRI selector and hard-coded label IDs, duplicated method logic, ground-truth-derived no-model proxy and misleading method names. Styles were presentation only. | Replaced demo with a local runner for audited commands, logs and output browsing. Removed the upload demo, guessed manifest construction, third dataset and interactive inference path. |
| notebooks/train_all_colab.ipynb | Extracted MRI and guessed labels for SegThy. Mixed in another task. | Staged commands using the two verified US manifests, no automatic data transfer. |
| LICENSE, .gitignore, src/__init__.py | Original MIT attribution, exclusions and package marker. | Retained. Keep patient data outside version control. |

## Mathematical specification

Let p be softmax probabilities at native resolution, K the number of classes, and s_i the array-axis spacing. For uncalibrated CUBS use unit pixel steps only. Define h = −Σ p_k log(p_k)/log K with 0 log 0 = 0. This is predictive entropy, not a calibrated error probability. E consists of both endpoints of every face-adjacent class change in argmax p. A constant prediction yields no intervention. A three-class map would include wall/lumen interfaces as well as background transitions.

Let l = min s_i. The band B comprises points at Euclidean sampling-aware distance at most r = l(1 + 2 mean_E h) from E. Set q = 1 − mean_B(h)/2 and τ = quantile_B(h,q). Select R = B ∩ {h ≥ τ and h > 0}. Higher mean uncertainty widens eligibility and lowers the quantile rank. Ties can select the entire band. A missed structure with no predicted interface cannot be recovered by this mechanism.

For normalized intensities x, compute b = x − G(x), with Gaussian standard deviations l/s_i. Estimate n = 1.4826 median_B |b − median_B b|. Let w_i = (l/s_i)^2. The gradient scale g is the 75th percentile of sqrt(w_i)|x_j−x_k| over neighboring pairs wholly in B. The conductance scale κ = hypot(n,g). Strength a = mean_R(h) n/(n + g + 10⁻⁸). A negligible scale or strength skips intervention. The MAD is a local high-frequency proxy that can include texture and tissue interfaces. It is not an ultrasound speckle variance estimator.

For N = ceil(12a) steps, use dt = 0.9 × 12a / (2N Σ_i w_i). For each selected voxel j compute the sum over its existing face neighbors k along axis i of

    w_i exp(−w_i (u_k−u_j)² / κ²) (u_k−u_j)

and add dt times that sum synchronously, starting from u=x. Missing outer neighbors give zero flux. Unselected voxels are fixed context. Each update is a convex combination because the sum of neighbor weights times dt is at most 0.9. This bounds intensities without an unsharp mask or clipping. Fixing the exterior does not conserve global intensity mass. Large normalized jumps reduce flux but anatomical boundary preservation is an empirical question.

Use the identical predictor f on u. Copy p outside R bit-for-bit and set the output inside R to f(u). Full tiled re-inference preserves the same window grid and context. Only the input edit and output replacement are local. This is not an acceleration claim. In D, f includes the Gaussian comparator on both passes. No label enters h, R, the parameter estimates or the second prediction.

The scale factors 2, 12, the gradient percentile, epsilon and Gaussian scale convention are prespecified design choices. The stability factor 0.9 supplies numerical margin. The budget 12 is heuristic, not a stability theorem. Parameters vary by case but may coincide on similar inputs. Freeze these choices before test evaluation. On development subjects test sensitivity to the budget, band, quantile and noise model. Record skipped cases. Noise or entropy can be high in genuinely ambiguous anatomy and confidence may be miscalibrated.

## Training and evaluation protocol

Retain residual U-Net logits with two classes. Use 0.65 foreground soft Dice loss (unit smoothing) plus 0.35 weighted cross entropy (background 1, foreground 1.5). Ignore padding and unknown columns in both terms. Train one random patch per scan per epoch with 85% foreground-centered sampling, jitter, last-axis flips, intensity changes and optional Gaussian perturbation. Inspect orientation before using flips and reassess the augmentation distribution on validation only. AdamW uses weight decay 0.0001, gradient norm cap 1, and learning rate reduction on validation plateau. Batch size defaults to one. The epoch seed determines shuffle, augmentations and torch state. This permits exact epoch-boundary restart on the tested CPU environment. GPU determinism and cross-version bitwise identity are untested.

Inference uses half-window strides with endpoint coverage, positive separable Hann weights floored at 0.1 per axis, normalized probability accumulation on CPU and one window per forward pass. Only the network activations are patch bounded. Arrays for distance transforms, CGBPE and evaluation still scale with volume size. Inspect RAM and runtime before full-volume studies.

A/B/C/D form a two-factor comparison. B applies one Gaussian filter of standard deviation l per spatial axis in physical coordinates. Gaussian smoothing is neither TV minimization nor CMF. Argmax with background on exact ties is fixed. No post-hoc connected component cleanup. A warm-up precedes randomized arm order per case. Each arm includes its own inference, CPU transfer, processing and argmax. Timing excludes file reading, metrics and plot writing. Repeat timings on fixed hardware for a speed claim.

For masks A and B restricted to the annotated domain, Dice = 2|A∩B|/(|A|+|B|) and IoU = |A∩B|/|A∪B|. Surfaces are foreground centers incident to background under face connectivity. Outside the array counts as background, unknown neighboring columns do not. Compute both directed nearest-surface distance vectors using Euclidean distance transforms. ASSD is their pooled mean. HD95 is the larger of the two directional 95th percentiles. Surface Dice is the pooled fraction at distance ≤ 1 mm by default, or ≤ 1 pixel without calibration. This is a sample-count convention, not area-weighted surfel evaluation. For high anisotropy perform an area-weighted sensitivity analysis before comparing with published results. The tolerance is a benchmark setting with no claimed clinical significance.

Both empty gives overlap and surface Dice 1. One empty gives 0. Distances in either case are undefined. Report empty flags and denominators. Positive-only loaders reject absent targets rather than conflating unlabelled scans with negatives. Subject means propagate undefined distances. Summary means use defined subjects and show counts. Pairwise deltas use common finite subjects, method minus A. Positive overlap and negative distance deltas favor the intervention. Confidence intervals are descriptive percentile intervals from 2,000 paired subject bootstrap draws and are omitted for fewer than two subjects. Do not use a finite-distance mean alone when failure rates differ. No multiplicity-adjusted significance claims. Compare D against B as a secondary analysis from matched subjects.csv rows. Never combine units or studies.

## Prior work and novelty boundary

- [Zhou et al., IEEE TMI, 2020](https://pubmed.ncbi.nlm.nih.gov/32142426/) combined Voxel-FCN with continuous max-flow for 3D wall analysis. This benchmark changes both architecture and refinement.
- [Yu and Acton, 2002](https://pubmed.ncbi.nlm.nih.gov/18249696/) established speckle-reducing anisotropic diffusion for ultrasound and radar. Our gradient conductance does not implement their SRAD equation.
- [Kirillov et al., PointRend, 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Kirillov_PointRend_Image_Segmentation_As_Rendering_CVPR_2020_paper.html) selectively refines uncertain locations using learned point predictions.
- [Uncertainty-aware 3D refinement, 2026](https://doi.org/10.1016/j.bspc.2026.110386) describes feature-level correction in a dual-path segmentation framework.

The candidate contribution is the particular coupling of a per-scan uncertainty band with local noise and contrast statistics, bounded image diffusion, reuse of the frozen network and strict output locality. This focused literature check establishes overlap with prior work. It cannot establish priority. A claim of benefit requires matched expert-labelled comparisons, independent replication and stronger controls such as global diffusion, fixed-parameter masked diffusion and random regions matched for size.

## Evidence and next decisions

TEST_LOG.txt records 17 synthetic tests, 16 passes and one NiBabel skip. Local Python 3.12 used CPU torch 2.8.0.dev20250610+cpu, NumPy 2.1.3, SciPy 1.15.3, Pillow 11.2.1 and PyYAML 6.0.2. The pinned stable PyTorch build and NiBabel installation were not verified here. Repeat in a clean environment and require the NIfTI test before SegThy work. Both synthetic runs used six toy scans, two epochs, base width one and a single held-out subject each. The geometry test used NPZ files with a known affine. Tests include endpoint coverage through tiled inference, paired summaries, noise perturbations, unchanged exterior, overlap conventions, wrong grids and IDs, duplicate bytes, split leakage, ignored padding, tiny tensors, restart equality and CAIN nesting. The interface passed JavaScript syntax and local GET checks. Interactive browser workflows, Colab, CUDA and full-size scans remain untested. Synthetic scores have no clinical meaning.

## Separate CAIN track

1. Obtain approved access, the complete paper and supplements, protocol, scan geometry, subject/timepoint identifiers and expert contours. Reconcile the study population and evaluation folds with the authors. Validate image orientation, region of interest, acquisition extent and any resampling with documented inverses.
2. Write a separate CAIN adapter. Convert expert contours to filled 3D interiors only under a validated interpolation rule. Verify nested LIB within MAB on identical grids. src/cain.py maps outside to 0, wall to 1 and lumen to 2. Its evaluator computes LIB and MAB region metrics, and signed wall-volume error in mm³ from the wall-count difference times voxel volume for orthogonal grids.
3. Establish a separate three-output U-Net feasibility baseline with a multiclass loss. The current trainer is binary. Implement the actual Voxel-FCN, paper-specific preprocessing, training and multi-class CMF separately from the interim harness. Verify the energy, flow constraints, optimization stopping criteria and discretization against reference examples. None is implemented as a paper replica here.
4. Reproduce the reference evaluation with matched extents, subject folds, surface definitions, observer conventions and VWV statistics. Only after locking that reproduction, add CGBPE as a separate ablation. Do not infer VWV from CUBS or SegThy.

