# Expert-reference contract

The source archive contained no raw release. The original path patterns are hypotheses. A dataset website is insufficient to verify file coordinates or the numeric label map.

## Shared CSV rules

Use one row per scan and a single predeclared expert-reference policy. Use stable pseudonymous subject IDs across sides, visits, operators and sweeps. Preserve leading zeros. Supply unique case_id using letters, digits, underscore or hyphen. All paths are absolute or relative to the source CSV directory. Use annotation=manual, modality=US, a nonempty expert code and a release identifier only after verification. These assertions cannot authenticate a rater. Use one release per manifest. Leave split blank throughout for seeded assignment or provide a complete train/val/test assignment. The script rejects duplicate source bytes, repeated cases and overlapping subject IDs. Re-encoded copies and incorrect IDs require human review. Never infer identity solely from a filename prefix.

Keep a local mapping log with release DOI/version, acquisition group, subject key source, expert identity code, coordinates, calibration conversion, eligibility, source paths and exclusions. Verify data use conditions. Never share identifiable manifests or panels.

## CUBS

[Mendeley v1](https://data.mendeley.com/datasets/fpv535fss7/1) describes three manual and five computerized segmentations. Review the archive README and analyst directories. Exclude computerized traces. The old notebook assumed IMAGES/*.tiff, SEGMENTATIONS/Manual-A1/*-LI.txt and *-MA.txt, and CF/*_CF.txt. These names were not verified. Do not infer CF units. If the release states pixels/mm, take the reciprocal. If it states mm/pixel, retain the value.

Use pixel_spacing_mm as one number for isotropic pixels or two semicolon-separated numbers in row;column order. Leave blank only for pixel evaluation. Use a single grayscale or RGB raster (Pillow) or .npy. Keep native resolution. Confirm any color overlays are absent from inputs. Verify origin, axis order, near/far side, scan orientation, observer, gaps and endpoints visually.

Choose exactly one reference form.

- li_contour and ma_contour are headerless N by 2 arrays in .txt (whitespace), .csv or .npy. Set coordinates=xy0_far only for continuous far-wall traces in zero-based x,y with positive y downward. Reverse a descending x order if needed. Treat one-based, transposed, gapped, near-wall, closed and nonmonotonic data as requiring documented conversion. A gap cannot be detected reliably from vertex separation alone. Do not connect missing segments. At shared integer columns the strip includes centers with LI(x) <= y <= MA(x). Uncovered columns are excluded. Inspect for rasterization bias in thin strips. This assumes the whole imaged column outside the annotated strip is negative for the target far-wall strip.
- wall_mask is an aligned, fully annotated manual binary raster or .npy with values 0/1 or 0/255. Leave both contour fields blank. Do not turn a partial annotation into a full background mask.

For interobserver agreement use a separate paired analysis on the same valid domain for each reader. Do not stack repeated readers as independent scans. Current comparison uses one primary reference and reports wall-strip surfaces, not separate subpixel LI and MA curve errors.

## SegThy

[TUM](https://www.cs.cit.tum.de/en/camp/publications/segthy-dataset/) describes repeated acquisitions and evolving labels. The [mirrored 2023 ultrasound README](https://huggingface.co/datasets/MedOtter/SegThy/blob/main/Readme_US.txt) describes manual carotid and jugular annotations in ground_truth_data of the volunteer US collection, distinct from network_results. Check the release in hand against this description. Do not extend this finding to all scans or the patient collection. Exclude MRI, automated segmentations, thyroid-only data and cases without verified manual carotid targets. Verify common-carotid coverage with the release owner before using target=common_carotid. No verified target means no eligible experiment.

Provide image and label paths to matching 3D NIfTI files (.nii or .nii.gz). Set label_id explicitly, using semicolons for a verified union. Require each requested ID present in that scan. Use side-specific IDs when required. Only foreground-positive studies are supported here. Missing annotation and genuine negative cases need distinct metadata before inclusion. The loader rejects inconsistent grids, non-mm units, shear, nonintegral IDs and conflicting qform/sform. It preserves native array axes and derives sampling from affine column lengths. It does not canonicalize, interpolate or override spacing. Check orientation consistency across cases before training. A coincident affine cannot prove anatomical correspondence. An optional .npz with data and affine_mm supports synthetic fixtures or independently verified exports. It is not an automatic converter.

## If a check fails

Quarantine the case and determine why. Correct the mapping from primary records, review a new overlay, regenerate a versioned manifest and freeze splits before analysis. Never fix a discrepancy by silently resizing, substituting another label or choosing a mapping that improves test Dice.

