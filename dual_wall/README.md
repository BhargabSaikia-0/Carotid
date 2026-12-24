# Dual-wall CUBS experiment

Extract the dual_wall folder next to app.py under D:\ML\env\Carotid-Western. Leave the original data and benchmark unchanged. This is a separate command-line experiment using the original environment plus Tkinter for editing. Run from PowerShell in that environment.

    Set-Location D:\ML\env\Carotid-Western\dual_wall
    python smoke.py
    python propose.py --limit 10
    python edit.py clin_0001_L --proposal

Open proposals/*.png for previews. Limit 0 processes the training partition. Orange is an unverified upper-wall suggestion, blue is an inferred lumen, green is the original Manual-A1 far-wall strip. These previews require lower-wall annotations and cannot measure autonomous model accuracy. No validation/test proposals are generated. The original inspection page continues to show only its original labels.

The heuristic searches above the annotated lower boundary for a bright-to-dark transition and a relatively dark intervening region. It uses a smooth dynamic-programming path and searches above that for an opposing gradient. The 2–12 mm and 0.25–2 mm search ranges, contrast weights and continuity costs are provisional heuristics. The upper outer edge can be invisible, the path may follow artifacts and the wall may be thicker than suggested. Never use these outputs as clinical measurements. Check coordinates, calibration, burned-in annotations and calipers. Cite Meiburger et al., CUBS, doi 10.1016/j.ultrasmedbio.2021.03.022.

## Review protocol

Have a qualified reader define the target interfaces and visibility rules before annotation. For independent tracing omit --proposal, for example python edit.py clin_0001_L. Trace each named line on the native grid, left to right. The editor interpolates between points within their shared horizontal span. Use a single continuous visible segment only, do not bridge invisible boundaries. Exclude and record unsuitable cases separately. A draft is not an approval. The native editor requires a desktop display large enough for the scan.

Keep independent validation and test readers blinded to proposals, model outputs and prior masks. Use original subject partitions. For proposal-assisted training review all four traces, including the existing far-wall label. Save the draft, obtain actual expert approval, retain the review record, and copy approved files into an approved folder. Only then add one row per case to reviews.csv. Columns are case_id,contours,expert,source,status. Use the original case ID, relative path such as approved/clin_0001_L.csv, reviewer code, corrected or independent, and expert_approved. Source corrected is training only. These metadata checks cannot authenticate human approval. Files use x,upper_outer,upper_inner,lower_inner,lower_outer in zero-based pixel coordinates with y increasing down. Unknown columns are ignored. Draft paths are never imported automatically.

## After review

    python prepare.py
    python train.py --task cubs --manifest dual.csv --out runs/dual
    python compare.py --task cubs --manifest dual.csv --checkpoint runs/dual/best.pt --out runs/evaluation

Use a new output folder for each experiment. Only approved cases are included. All three partitions must be represented. Preserve a cohort and exclusion log. Run the comparison only after locking settings. Per-region summaries are in upper, lumen and lower. Model classes are background 0, upper 1, lumen 2 and lower 3. Loss combines masked cross entropy and mean foreground soft Dice. Validation averages the three Dice scores per scan then by subject. A is baseline, B is Gaussian probability smoothing, C uses CGBPE, D uses smoothing and CGBPE. Inference takes the image alone. Predictions can violate anatomical ordering. Review failures and report each class separately. Existing binary weights are incompatible.

## Evidence

Ten training previews generated, one inspected visually. Synthetic CPU smoke test passed for four-class training, masked columns, review gates and twelve region/method combinations. Desktop editor syntax checked only. No real four-class model has been trained or validated. Package omits patient files, clinical data and trained checkpoints.

Web integration: launch python app.py from the parent folder. Choose Dual-wall research and Preview 10. Results are in runs/dual_previews. The editor also reads this folder. Use Prepare reviewed labels after expert review, then Train and Compare. Web checkpoints use runs/dual. Do not mix web and CLI run folders.
