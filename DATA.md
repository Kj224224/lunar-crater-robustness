# Data Card & Provenance (`DATA.md`)

## 1. Primary Data Sources

### 1.1 Imagery: LRO LROC WAC Global Morphology Mosaic (100 m/px, June 2013)
- **Official Landing Page:** https://astrogeology.usgs.gov/search/map/moon_lro_lroc_wac_global_morphology_mosaic_100m
- **Official GeoTIFF URL:** https://planetarymaps.usgs.gov/mosaic/Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif (resolves to `https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif`)
- **ASU LROC Reference:** https://wms.lroc.asu.edu/lroc/view_rdr/WAC_GLOBAL
- **Access Date:** 2026-12-09
- **Licence & Terms:** **Public Domain** (`Access Constraints: public domain`, `Access Scope: PDS`, `Use Constraints: Please cite authors` — NASA/GSFC/Arizona State University & USGS Astrogeology Science Center).
- **Technical Specs (from PDS `.lbl` & GeoTIFF header):**
  - Dimensions: `109,164 × 54,582` pixels, 1 band (`uint8`), `nodata = 0`.
  - Projection: `SimpleCylindrical MOON`, Planetocentric latitude, Positive East longitude (`[-180°, +180°)`), spherical Moon radius `1,737,400 m`, equatorial scale `100.0 m/px` (`303.2333 px/deg`).
  - Illumination: Global morphology mosaic compiled from >15,000 LROC WAC images acquired at moderate-to-high solar incidence (~55°–80°) for morphological uniformity. Individual tile solar incidence angles are **not** preserved per pixel in the global mosaic; therefore, illumination robustness in Step 4 uses documented synthetic photometric shifts (gain, gamma, directional shading).
- **Size & Download Strategy:** Full global mosaic is `5,959,263,751` bytes (~5.55 GB). To stay well under the 5 GB download threshold, `src/crater_seg/download.py` streams only the three 6° latitude bands needed (`~596 MB` total via HTTP `Range` requests) and saves 12 regional GeoTIFF crops to `data/raw/regions/`.

### 1.2 Labels: Moon Crater Database v1 (Robbins, 2018/2019)
- **Official Landing Page:** https://astrogeology.usgs.gov/search/map/Moon/Research/Craters/lunar_crater_database_robbins_2018
- **Direct Bundle URL:** https://astrogeology.usgs.gov/ckan/dataset/f89f5478-b69a-486c-b9b5-30d7b0c5ad2b/resource/c4f25cc2-4f8a-4207-a845-5e176da3ac5a/download/lunar_crater_database_robbins_2018
- **Access Date:** 2026-12-09
- **Licence & Terms:** **Public Domain** (`Access Scope: PDS`; scientific citation: Robbins, S. J., 2019, *"A New Global Database of Lunar Impact Craters >1–2 km: 1. Crater Locations and Sizes, Comparisons with Published Databases, and Global Analysis"*, *J. Geophys. Res. Planets*, 124(4), 871–892, https://doi.org/10.1029/2018JE005592).
- **Technical Specs:** `96,227,201` bytes (91.77 MB `.zip`) containing `lunar_crater_database_robbins_2018.csv` (238.48 MB, `1,296,796` total craters, all `DIAM_CIRC_IMG >= 1.0 km`, Positive East longitude in `[0°, 360°)`).

---

## 2. Coordinate Alignment & Mask Construction

1. **Longitude Convention Reconciliation:** Robbins longitudes (`[0°, 360°)`) are wrapped to `[-180°, +180°)` (`((lon + 180) % 360) - 180`) to match the LROC WAC SimpleCylindrical CRS.
2. **Map-Projection Scale Correction ($\cos\phi$):** In SimpleCylindrical projection (standard parallel `0°`), meridional scale is constant (`100 m/px`) while zonal pixel spacing foreshortens by $\cos(\phi)$. A crater of diameter $D$ (km) at latitude $\phi$ maps to pixel semi-axes:
   $$r_x = \frac{D \cdot 500}{100 \cdot \cos(\phi)}, \qquad r_y = \frac{D \cdot 500}{100}$$
   We restrict regions to $|\phi| \le 22^\circ$ ($\cos(\phi) \ge 0.927$) and apply exact $\cos(\phi)$ scaling in `src/crater_seg/projection.py`.
3. **Diameter Filtering:** Craters with `1.0 km <= DIAM_CIRC_IMG <= 50.0 km` are rasterized (1.0 km = 10 px diameter at equator; 50 km upper bound prevents single basins from filling entire 25.6 km × 25.6 km tiles).
4. **Dual-Channel Targets:** Craters are drawn largest-to-smallest into:
   - `interior` (`uint8`): filled crater disc (`1` inside rim),
   - `rim` (`uint8`): `2 px` rim annulus (`1` on rim boundary). Drawing largest-to-smallest preserves nested crater rims for watershed instance separation.

---

## 3. Geographically Disjoint Splits

All 12 regional blocks (`6° lat × 15° lon` each) are separated across splits by at least **10° longitude (~303 km)** or **13° latitude (~394 km)**. Train regions use `stride = 192 px` (within-region only); validation and test regions use strictly non-overlapping `stride = 256 px` tiles.

| Region ID | Split | Terrain | Lat Range (°) | Lon Range (°E) | Tiles (256×256) | Centered Craters |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `train_mare_nw` | train | mare | 16 to 22 | -55 to -40 | 207 | 241 |
| `train_mare_eq_e` | train | mare | -3 to 3 | 20 to 35 | 207 | 1,908 |
| `train_mixed_s` | train | mixed | -22 to -16 | -40 to -25 | 207 | 1,459 |
| `train_mixed_ne` | train | highland | 16 to 22 | 105 to 120 | 207 | 2,838 |
| `train_high_se` | train | highland | -22 to -16 | 105 to 120 | 207 | 3,456 |
| `train_high_sw` | train | highland | -22 to -16 | -145 to -130 | 207 | 2,612 |
| `val_mare_eq_w` | val | mare | -3 to 3 | -40 to -25 | 119 | 522 |
| `val_mare_n` | val | mare | 16 to 22 | 15 to 30 | 119 | 541 |
| `val_high_eq_far` | val | highland | -3 to 3 | 140 to 155 | 119 | 4,591 |
| `test_mare_oc` | test | mare | -3 to 3 | -65 to -50 | 119 | 479 |
| `test_mixed_se` | test | mixed | -22 to -16 | 25 to 40 | 119 | 2,617 |
| `test_high_nw` | test | highland | 16 to 22 | -145 to -130 | 119 | 2,372 |

---

## 4. Dataset Card & Class Balance

From `data/processed/dataset_card.json` and `data/processed/tiles_metadata.csv`:

| Split | Tiles | Regions | Crater Interior Pixel Fraction | Crater Rim Pixel Fraction | Zero-Crater Tiles | Centered Craters (1–2 / 2–5 / 5–15 / 15+ km) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **train** | 1,242 | 6 | 23.71% | 3.29% | 65 | 20,266 (`13,698 / 5,453 / 939 / 176`) |
| **val** | 357 | 3 | 16.85% | 2.74% | 31 | 5,340 (`3,807 / 1,274 / 223 / 36`) |
| **test** | 357 | 3 | 17.63% | 2.84% | 15 | 5,117 (`3,473 / 1,336 / 272 / 36`) |

**Class imbalance notes:**
- At the pixel level, crater interiors occupy ~17–24% of pixels, while crater rims occupy only **~2.7–3.3%** of pixels (with strong highland vs. mare regional variance: mare tiles have sparse small craters, while highland tiles have dense overlapping crater fields). We address this using combined `BCE + SoftDice` loss and `pos_weight=5.0` on the rim channel.
- At the object level, **~68–71%** of craters lie in the `1–2 km` bin (`10–20 px` diameter at 100 m/px), near the Robbins catalogue completeness floor (~1–2 km). Sub-1 km craters (~3–9 px) are visible in the LROC WAC imagery but **unlabelled** in Robbins, which introduces unavoidable label incompleteness (apparent "false positives" when a detector spots crisp ~700–900 m craters).
