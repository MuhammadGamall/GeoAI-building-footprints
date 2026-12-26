# Irrigated farm monitoring, Al-Kharj (Saudi Arabia)

Maps irrigated land and centre-pivot fields from Sentinel-2: one low-cloud date per month, cloud mask, yearly
maximum NDVI above 0.45, then Hough circle detection on the irrigated mask. No trained model is used.

| Year | Irrigated land (km2) | Pivot circles found | Area of those circles (km2) |
|---|---|---|---|
| 2019 | 69.4 | 110 | 23.5 |
| 2026 | 82.6 | 114 | 22.2 |

![2026](images/alkharj_2026.jpg)

## Limitations

- Not validated against a field reference, so no accuracy figure is given.
- Partly planted, faded or clustered pivots are often missed; the circle count is a lower bound of visible pivots.
- The 2026 composite uses the scenes available up to the run date (26 December 2026).

Contains modified Copernicus Sentinel data (2019, 2026), accessed through Microsoft Planetary Computer.
