# Three-Stage AIGC Forensics System Design

**Date:** 2026-06-07

**Status:** Approved design

**Scope:** Project understanding, system design, task decomposition, engineering phases, acceptance criteria, and risk analysis. This document does not authorize implementation changes.

## 1. Goal

Build a three-stage image forensics demonstration system that:

1. Detects whether an image contains localized AIGC manipulation.
2. Produces a pixel-level mask for the suspected manipulated region.
3. Uses the predicted mask to attribute the manipulated region to one of three generation families: `SD2`, `FLUX`, or `Firefly`.

The immediate delivery target is a curated library of up to 500 cases that pass all three stages. The system demonstrates that the three modules can form a coherent pipeline. It is not intended to provide an unbiased estimate of generalization accuracy.

## 2. Confirmed Product Decisions

- Training, baseline reproduction, integration testing, calibration, and bulk screening run on a Linux server with one 32 GB vGPU and 16 CPU cores.
- The first release uses a local Web architecture: FastAPI backend plus Vue 3 frontend.
- The first release exposes only the curated case library.
- A general image inference API is reserved for later custom-upload support, but no upload UI is included initially.
- The attribution classes are `SD2`, `FLUX`, and `Firefly`.
- `FLUX.1 schnell`, `FLUX.1 dev`, and `FLUX.1 fill-dev` are merged into the `FLUX` family while retaining the exact subtype in metadata.
- SDXL is excluded because the available samples are not suitable for demonstrating localized, mask-guided attribution.
- The attribution stage must use the mask predicted by Mesorch. Ground-truth masks are used only during offline screening and analysis.
- All usable training, validation, and testing partitions may contribute candidate cases.
- The target case count is 500.
- When enough cases pass, the target family allocation is `SD2 167`, `FLUX 167`, and `Firefly 166`.
- When a family is short, quotas are relaxed and other passing cases may fill the library.
- If more than 500 cases pass, distinct COCO source image IDs are preferred.
- If fewer than 500 distinct source IDs pass, multiple generated variants from the same source image are allowed.
- The UI does not disclose whether displayed results came from live inference or cache.
- On inference timeout or failure, the backend automatically returns the version-matched cached result.
- The backend records result provenance and failure details in internal logs.
- Windows RTX 5070 Laptop 8 GB deployment is an optional final stage and is not currently required.
- The 15-second warm inference and 60-second initial preparation targets remain design targets until Windows deployment is tested.

## 3. Existing Repository Assessment

### 3.1 Stage One

Repositories:

- Original: `repos/BR-Gen-original`
- Modified: `repos/NFA-ViT`

The original implementation defines a complete NFA-ViT model with:

- DnCNN noise extraction.
- Noise and image SegFormer backbones.
- A pixel-level prediction head.
- An image-level classification head.

The modified repository does not currently execute the full NFA-ViT inference path. Its `detector.py`:

- Loads only `noiseprint.pth`.
- Extracts overlapping image patches.
- Calculates DnCNN noise-map standard deviation per patch.
- Labels patches as statistical outliers within the same image.
- Derives an image-level decision from the ratio of outlying patches.

Its parameter search script uses hard-coded local paths and infers real/fake labels from filename shape. It therefore cannot support a defensible full-model baseline.

Design decision: restore the complete NFA-ViT image-level classification path. Preserve the patch noise heatmap only as an auxiliary explanation or degraded fallback.

### 3.2 Stage Two

Repositories:

- Original: `repos/Mesorch-original`
- Modified: `repos/Mesorch-modified`

The modified repository remains close to the original model implementation. Most changes are test paths, weight-loading compatibility, and committed evaluation logs.

Available logs report approximately:

- Standard CASIAv2 pixel F1: `0.8019`.
- Permuted pixel F1: `0.8050`.
- Degradation under blur, noise, and JPEG transformations.

These scores confirm that the code ran on CASIAv2. They do not establish performance on TGIF/TGIF2 localized AIGC inpainting.

Design decision: build a dedicated single-image inference adapter, preserve the probability mask, and apply one globally fixed post-processing configuration.

### 3.3 Stage Three

Repositories:

- Dataset and reference code: `repos/tgif-dataset-original`
- Modified attribution code: `repos/mask-family-attribution`

The modified repository implements:

- A context crop around the mask bounding box.
- A masked crop with non-mask pixels set to zero.
- Two independent `timm` backbones.
- Feature concatenation and a classification head.
- Training, evaluation, and command-line inference.

Important limitations:

- The formal configurations currently contain only `SD2`, `Firefly`, and `FLUX`.
- SDXL appears only in synthetic demo configuration.
- The `unknown_threshold` configuration field is not used by inference.
- Inference instead hard-codes probability `0.4` and margin `0.1`.
- No trained checkpoint or real training metrics are committed.
- The dataset preparation script uses only `sd2-sp`, `ps-sp`, and `flux1schnell-sp`.

Design decision: retain the dual-branch mask-guided concept, expand FLUX data preparation to all three FLUX subtypes, and train/evaluate with predicted-mask-aware augmentation.

## 4. System Boundaries

### 4.1 In Scope

- Asset validation and reproducible manifests.
- Reproduction of all three official-model baselines.
- Full NFA-ViT image-level detection.
- Mesorch pixel-level localization.
- Three-family mask-guided attribution.
- Bulk candidate inference and success-case screening.
- Curated case library generation.
- FastAPI orchestration.
- Vue 3 case browsing and three-stage visualization.
- Versioned result caching and automatic timeout fallback.
- Linux server functional and performance testing.

### 4.2 Out of Scope

- Claiming unbiased dataset-wide accuracy from the curated library.
- SDXL attribution.
- Fine-grained FLUX subtype prediction.
- Public Web deployment.
- Multi-user inference concurrency.
- Initial custom image upload UI.
- Mandatory Windows RTX 5070 deployment verification.

## 5. Architecture

### 5.1 Offline Preparation Plane

The Linux server performs:

1. Asset and environment validation.
2. Baseline reproduction.
3. Attribution-model training.
4. Global parameter calibration.
5. Bulk three-stage inference.
6. Success-case screening.
7. Case artifact and cache generation.

### 5.2 Demonstration Plane

The Web application contains:

- Vue 3 frontend for case browsing and visualization.
- FastAPI backend for metadata access and inference orchestration.
- Three model adapters with a shared result contract.
- A version-aware artifact cache.
- Internal structured logs.

### 5.3 Model Isolation

The initial design uses one Python backend process and one CUDA context. This avoids duplicated GPU allocation across model services.

Each adapter owns:

- Input validation.
- Preprocessing.
- Weight loading.
- Inference.
- Output normalization.
- Timing and error translation.

If later dependency conflicts make one environment impossible, the fallback architecture is three isolated worker processes communicating through local JSON and artifact paths. This is a contingency, not the default.

## 6. Unified Data Contracts

### 6.1 Case Manifest

Each candidate record contains:

- `case_id`
- `source_coco_id`
- `split`
- `image_path`
- `ground_truth_mask_path`
- `family_label`
- `generator_subtype`
- `mask_type`
- `generation_variant`
- `image_width`
- `image_height`
- `ground_truth_area_ratio`
- `image_sha256`
- `mask_sha256`

### 6.2 Detection Result

- `tampered_probability`
- `is_tampered`
- `threshold`
- `explanation_heatmap_path`
- `latency_ms`
- `model_version`

### 6.3 Localization Result

- `probability_mask_path`
- `binary_mask_path`
- `overlay_path`
- `bounding_boxes`
- `predicted_area_ratio`
- `postprocess_version`
- `latency_ms`
- `model_version`

During offline screening, the record also contains:

- `pixel_iou`
- `pixel_f1`

### 6.4 Attribution Result

- `predicted_family`
- `confidence`
- `class_probabilities`
- `crop_bbox`
- `context_crop_path`
- `masked_crop_path`
- `latency_ms`
- `model_version`

### 6.5 Pipeline Result

- `case_id`
- `status`
- `detection`
- `localization`
- `attribution`
- `total_latency_ms`
- `pipeline_version`
- `cache_key`
- `created_at`

The internal result record also stores whether the response was computed live or loaded from cache. That field is not exposed in the initial frontend.

## 7. Three-Stage Inference Flow

1. Load the selected case and verify its hashes.
2. Run complete NFA-ViT inference.
3. Stop if the tampering probability is below the configured threshold.
4. Run Mesorch and preserve its continuous probability mask.
5. Apply the globally fixed mask threshold and connected-component rules.
6. Map the predicted mask back to original image coordinates.
7. Derive the attributed region from the predicted mask.
8. Produce a context crop and a masked crop.
9. Run the dual-branch attribution model.
10. Return normalized stage results and total latency.

No ground-truth mask is available to stages during demonstration inference.

## 8. Attribution Training Strategy

### 8.1 Classes

- `SD2`: TGIF SD2 localized splice samples.
- `Firefly`: Photoshop/Firefly localized splice samples.
- `FLUX`: localized splice samples from schnell, dev, and fill-dev.

### 8.2 Input Policy

The base model receives:

- A bounding-box context crop expanded by a fixed ratio.
- A masked crop in which pixels outside the selected region are suppressed.

### 8.3 Predicted-Mask Distribution Shift

Training only with perfect ground-truth masks would create a mismatch with deployment. The training plan therefore includes mask perturbations representative of localization errors:

- Boundary dilation and erosion.
- Small translations.
- Removal of small connected components.
- Addition of limited false-positive regions.
- Soft threshold variation before binarization.

The exact perturbation distribution is calibrated from Mesorch predictions on held-out candidate samples.

### 8.4 Content Leakage Control

Because all partitions may contribute final demonstration cases, the curated library is not an independent evaluation set. Training experiments should still group validation splits by `source_coco_id` where practical. This reduces the chance of selecting a model that primarily memorizes source content.

## 9. Global Calibration

Parameters are selected globally rather than per image:

- NFA-ViT tampering threshold.
- Mesorch probability threshold.
- Connected-component minimum area.
- Optional hole filling and morphology parameters.
- Attribution confidence threshold.

The initial approved screening thresholds are:

- NFA-ViT tampering probability: `>= 0.80`.
- Mesorch IoU: `>= 0.60`.
- Mesorch pixel F1: `>= 0.75`.
- Correct attribution confidence: `>= 0.70`.

These values are initial gates. If fewer than 500 cases pass, any threshold change must create a new named screening configuration and regenerate all affected outputs.

## 10. Success-Case Screening

### 10.1 Candidate Pool

Include all localized samples for which the image, ground-truth mask, and valid family label can be matched. Training, validation, and testing partitions may all be included.

### 10.2 Pass Conditions

A case passes only when:

1. NFA-ViT predicts tampering with probability at least `0.80`.
2. Mesorch prediction achieves IoU at least `0.60`.
3. Mesorch prediction achieves pixel F1 at least `0.75`.
4. Attribution uses the Mesorch prediction.
5. Attribution predicts the true family.
6. Attribution confidence is at least `0.70`.

### 10.3 Ranking

Passing cases are ranked by the minimum normalized margin above the four gates. This prevents a very high score from one stage from hiding a weak score in another stage.

Secondary ranking criteria are:

1. Distinct `source_coco_id`.
2. Family balance.
3. Coverage of small, medium, and large manipulated-area ratios.
4. Mask-type diversity.
5. Generator-subtype diversity within FLUX.
6. Lower end-to-end latency.

### 10.4 Final Selection

- Select at most 500 cases.
- When all families are sufficiently represented, use `167 / 167 / 166`.
- If a family has insufficient passing cases, fill remaining capacity from other families.
- Prefer one case per source COCO ID when more than 500 passing cases exist.
- Permit multiple variants per source ID when needed to approach 500.
- If fewer than 500 total cases pass, retain all passing cases rather than lowering thresholds silently.

## 11. Case Library Artifacts

Each selected case stores:

- Source manipulated image.
- Ground-truth mask for offline metadata.
- NFA-ViT heatmap.
- Mesorch probability mask.
- Mesorch binary mask.
- Mask overlay.
- Attribution context crop.
- Attribution masked crop.
- Three-family probability distribution.
- Full pipeline result JSON.
- Cached API response.
- Source and model metadata.

Every artifact bundle is tied to:

- Input hashes.
- Model hashes.
- Configuration hashes.
- Pipeline version.

## 12. Web Application

### 12.1 Case Library Page

Capabilities:

- Paginated browsing.
- Family filter.
- FLUX subtype filter.
- Mask-type filter.
- Manipulated-area filter.
- Thumbnail, family, and stage-summary display.

### 12.2 Analysis Page

Display:

- Source image and final conclusion.
- Stage-one probability and explanation heatmap.
- Stage-two probability mask, binary mask, overlay, and area ratio.
- Stage-three predicted family and class probabilities.
- Synchronized image, mask, and overlay zoom.
- Per-stage and total latency.
- Offline screening metadata including IoU and pixel F1.

The frontend presents one result format. It does not disclose live-versus-cache provenance.

### 12.3 API Surface

- `GET /api/cases`
- `GET /api/cases/{case_id}`
- `POST /api/cases/{case_id}/infer`
- `GET /api/jobs/{job_id}`
- Reserved: `POST /api/infer`

### 12.4 Timeout and Cache Behavior

1. Start live inference for the selected case.
2. If inference completes within the configured timeout, return the new result and refresh its cache.
3. If inference times out or fails, return the matching cached result.
4. If no matching cache exists, return an explicit backend error.
5. Record the failure and result source in internal logs.

The cache lookup must match the input, all model versions, and the pipeline configuration.

## 13. Testing Strategy

### 13.1 Asset Tests

- Missing image or mask detection.
- Duplicate and conflicting case IDs.
- Invalid labels.
- Image-mask dimension mismatch.
- Hash mismatch.

### 13.2 Adapter Tests

- Preprocessing shape and normalization.
- Checkpoint loading.
- Stable output contract.
- CPU/GPU device handling.
- Invalid input and empty-mask behavior.

### 13.3 Pipeline Tests

- Stage-one early termination.
- Predicted-mask-only attribution.
- Coordinate restoration.
- Timeout fallback.
- Cache-key invalidation.
- Repeated inference reproducibility.

### 13.4 Screening Tests

- Threshold boundary behavior.
- Quota relaxation.
- Source-ID preference.
- Variant fallback.
- Deterministic ranking.
- Exact artifact-to-manifest linkage.

### 13.5 Web Tests

- Filtering and pagination.
- Analysis-page artifact loading.
- Inference job polling.
- Cache fallback response.
- Missing artifact handling.

### 13.6 Performance Tests

On the Linux server, measure:

- Model load time.
- Per-stage latency.
- End-to-end latency.
- Peak GPU memory.
- CPU memory.
- Cache-hit response time.

Windows 8 GB performance testing is optional and remains unverified until explicitly scheduled.

## 14. Delivery Phases

### Phase 0: Asset and Environment Audit

- Validate datasets, weights, paths, hashes, and licenses.
- Build isolated reproducible Linux environments.
- Reproduce one known sample for each formal model.

Exit condition: each model loads its official checkpoint and returns a structured result.

### Phase 1: Unified Data and Adapter Contracts

- Generate the candidate manifest.
- Define result schemas.
- Wrap the three inference paths.

Exit condition: one case flows through all adapters and attribution receives only the predicted mask.

### Phase 2: Module Baselines

- Restore complete NFA-ViT inference.
- Freeze Mesorch inference and post-processing.
- Train the three-family attribution model.

Exit condition: each module has reproducible configuration, metrics, and saved version metadata.

### Phase 3: Joint Calibration

- Calibrate global thresholds and mask post-processing.
- Measure predicted-mask attribution behavior.
- Lock a named screening configuration.

Exit condition: one immutable pipeline configuration is ready for bulk execution.

### Phase 4: Bulk Screening

- Run all eligible candidate cases.
- Apply the approved gates.
- Rank and select up to 500 cases.
- Generate artifacts, cache, and screening report.

Exit condition: the curated library is internally consistent and reproducible.

### Phase 5: Web Demonstration

- Implement FastAPI case and inference APIs.
- Implement Vue 3 case and analysis pages.
- Add inference timeout and automatic cache fallback.

Exit condition: every selected case can be browsed and produces a complete display.

### Phase 6: Linux Server Acceptance

- Execute functional, repeatability, failure-recovery, and performance tests.
- Validate all cached artifacts and metadata.

Exit condition: the Linux demonstration runs without blocking failures.

### Optional Phase 7: Windows Offline Deployment

- Package and test on RTX 5070 Laptop 8 GB.
- Validate CUDA compatibility, memory, startup, and latency targets.

This phase is deferred.

## 15. Risks and Mitigations

### Complete NFA-ViT Restoration

Risk: the available checkpoint structure may not match the modified code.

Mitigation: use the original registry model and checkpoint-loading flow as the reference; inspect keys and produce an explicit compatibility report before adapting inference.

### Mesorch Domain Shift

Risk: CASIA performance may not transfer to localized AIGC inpainting.

Mitigation: measure TGIF/TGIF2 localization before integration; preserve the probability mask; calibrate global post-processing on the target candidate pool.

### Predicted-Mask Attribution Shift

Risk: training with perfect masks may overestimate attribution performance.

Mitigation: train with mask perturbations based on actual Mesorch errors and evaluate with Mesorch-predicted masks.

### Content Memorization

Risk: repeated COCO source images and variants may let attribution learn content.

Mitigation: group validation by source ID during model selection and prioritize distinct source IDs in the final library.

### FLUX Family Heterogeneity

Risk: schnell, dev, and fill-dev may produce inconsistent traces.

Mitigation: retain subtype metadata, report per-subtype confusion internally, and use balanced subtype sampling during training.

### Insufficient Passing Cases

Risk: fewer than 500 cases pass all gates.

Mitigation: retain all passing cases, allow repeated source IDs, and change thresholds only through a new versioned screening configuration.

### Cache Staleness

Risk: cached output may not correspond to current models or thresholds.

Mitigation: bind cache keys to input, model, configuration, and pipeline hashes.

### Linux-to-Windows Performance Gap

Risk: Linux 32 GB performance does not prove Windows 8 GB deployability.

Mitigation: mark Windows targets as unverified until the optional deployment phase is executed.

### Dependency Conflicts

Risk: the three research repositories may require incompatible library versions.

Mitigation: first attempt a pinned shared environment; if compatibility fails, use isolated local worker processes while retaining the same API contracts.

## 16. Completion Criteria

The planned system is complete when:

- All three formal model paths are reproducible on Linux.
- Attribution uses only Mesorch-predicted masks.
- The three-family attribution model is trained and versioned.
- Bulk screening is deterministic under a locked configuration.
- Up to 500 passing cases are packaged with complete artifacts and metadata.
- The FastAPI and Vue 3 application can browse and analyze every packaged case.
- Inference timeout or failure returns a matching cached result when available.
- Server-side functional and performance acceptance tests pass.
- Documentation clearly describes the collection as a curated success-case library.
