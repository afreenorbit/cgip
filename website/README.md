# CrowdQ results website

The **Present** navigation item opens `presentation.html`, a ten-slide scrollable talk covering the three research families, our Family C implementation, preprocessing, adaptive quadtree, training, comparisons, and limitations. Scroll or use any arrow key or Page Up/Down to change slides; Home/End jump to the first/last slide. Press `N` for speaker cues and `F` for fullscreen.

Run from the repository root so the site can load the existing images and result files:

```powershell
python -m http.server 8000
```

Open <http://localhost:8000/website/>. The site is static and has no build step. Its charts, images, and explorer read the project outputs in `outputs/`, `report/figures/`, and `data/real/`; generate or keep those files alongside the site.

The six-view comparisons for all 150 held-out images live in `outputs/showcase/all_images/`. To regenerate them from the saved models and per-image CSV, run:

```powershell
python scripts/build_website_comparisons.py
```

The [Steps page](steps.html) uses the saved 12-stage walkthrough in `outputs/walkthrough/ours_steps.jpg`. The [Compare page](compare.html) shows red head dots and the visual output of both CrowdQ variants and all three detector baselines for any held-out image.

The site bundles Hugeicons Free Stroke Rounded as a local WOFF2 font. Its MIT notice is in `assets/HUGEICONS-LICENSE.txt`.

The site uses a local copy of the free Hugeicons Stroke Rounded font for its UI icons. Its MIT license is in `assets/HUGEICONS-LICENSE.txt`; the favicon is `favicon.svg`.
