# CrowdQ results website

Run from the repository root so the site can load the existing images and result files:

```powershell
python -m http.server 8000
```

Open <http://localhost:8000/website/>. The site is static and has no build step. Its charts, images, and explorer read the project outputs in `outputs/`, `report/figures/`, and `data/real/`; generate or keep those files alongside the site.
