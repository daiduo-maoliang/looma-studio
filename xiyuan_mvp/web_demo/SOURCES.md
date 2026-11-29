# Offline capture samples

All three JPEGs are **CC0-1.0** derivatives of photographs / a scanned material
already licensed in this repository. No network, EXIF, provider credentials or
object recognition models are involved.

| Packaged JPEG | Original local source | Attribution / source record | Long edge | SHA-256 of packaged bytes |
|---|---|---|---:|---|
| courtyard.jpg | data/order23/urban_courtyard_3k.jpg | Greg Zaal, Urban Courtyard / Poly Haven, data/order23/SOURCES.md | 2048 | 56e35c0ff264f2949b9903f1be39e81d7351d25f2d0e1dc58f41341d4ec3ec41 |
| kloofendal.jpg | data/order23/kloofendal_1536.jpg | Greg Zaal, Kloofendal 48d Partly Cloudy / Poly Haven, data/order23/SOURCES.md | 1536 | 753e961ade00741821f514cc40ce269ad2eb4d5e83bda3ef7a9b829bc4fe4e20 |
| masonry.jpg | data/neural-validation/sources/brick_wall_005.jpg | Brick Wall 005 / Poly Haven, data/neural-validation/sources.json | 832 | eee2161d843a2c1bbb95a886d923a7d2b97ecedff9be33ef7c2e0f86505fd141 |

Preparation: convert to RGB, shrink longest edge with Pillow Lanczos preserving
aspect ratio, save JPEG quality 89, subsampling 0. The hashes above identify
the shipped inputs, independent of encoder versions used to recreate them.

Capture paths, crop locations and focus slips are fixed in `web_demos.py`.
The wide example uses unordered overlapping windows. The sphere example
projects **twelve pinhole views of a real spherical photograph**, estimates
poses from scratch, and leaves unobserved rays black. The video example is a
64-frame, 24 fps **synthesized camera sweep**, not a field recording. The
mosaic uses shuffled, overlapping crops of the brick photograph. Only these
camera frames/tiles enter the solvers, never the positions or original atlas.

The five pair studies in `builtin_demos.py` reuse the exact same three JPEGs
(**zero new photographic assets**). The courtyard is a pair of overlapping
crops. The wall has a smooth, localized vertical displacement; the HDR views
have different channel gains. The walker is an original anonymous illustrated
figure composited at two positions in the courtyard, not a photograph of a
recognizable person. For the wide landscape, two yawed virtual cameras sample
the Kloofendal sphere through a Brown barrel lens (k1 = −0.28). These are
controlled photographic studies, not independent real-camera acquisitions;
the application always computes the alignment and output from the two views.
