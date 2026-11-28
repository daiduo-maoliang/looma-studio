# Order 8 frozen fixtures

Recreate / verify from the project root:

    .venv\Scripts\python scripts\prepare_order8_fixtures.py --group all
    .venv\Scripts\python scripts\prepare_order8_fixtures.py --group manifest

The manifest is an input freeze, not a completion receipt for later model runs. It records source digests and historical telemetry, not previously scored LPIPS. The only images permitted at a generator boundary are the three PNGs in `inputs/<id>/`. Never supply `eval/`, source images, or observation pairs to a generative model. `score_mask` is for offline scoring and is not interchangeable with the model edit mask (particularly Group B).

* **A:** SHA-verified original controlled fixtures. Reused SD1.5 means the 25-step CFG-corrected Order 5B run, not the older Order 3 canny variant.
* **B:** Original Group 2 from Order 3. Its scored centers exclude transformed truth's invalid border. These scenes share parent materials with A, not 4 extra independent source materials.
* **C:** Grayscale grass / gravel and RGB coffee are CC0 according to the installed scikit-image data documentation. The fourth is the CC0 Poly Haven brick photo. Smaller sources are scaled isotropically to fill the 832 × 576 native canvas before taking a center crop. The additional brick takes a (192,0,832,576) native crop (no resampling) and receives an extra signed exposure gradient on the *observations*. Its original-photo scoring pixels are disjoint from the A brick. The displacement, blur, 48-pixel overlap, 27-pixel graph-cut band, 10-pixel inward soft blend and the three fusion implementations are the exact same generator as A.
* **Real:** Native photos, no reference. The APAP column is regenerated at original resolution before cropping. A's embedding in each canvas is verified against the original input image pixel for pixel; all four panels cover the same native-A coordinates. Negative coordinates refer to parts of the panorama outside original A. The `native_A_window_xywh`, `zoom_xyxy`, outer-canvas padding, APAP status, and repair base are recorded per case.
* For the red-brick intersection, guardbar, and Wanda, the repair base **is** APAP + optimal seam. The other five preserve the historical Order 2 repair base and footprint (the APAP column is an independent geometric comparator). Guardbar's subject was avoided by the graph cut; its repair focuses on the nearest actual APAP seam rather than inventing an error inside the post. CMU's square includes reflected display context at top and right; padding is not editable.

Original CPU fusion, T4 local inference and remote service wall-time measurements are different timing scopes. Only the evaluator stage is uniformly timed on the same T4. No provider-side memory is observable; do not treat missing memory as a measured 0.
