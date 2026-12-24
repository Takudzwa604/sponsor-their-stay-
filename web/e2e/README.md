# Browser end-to-end checks

Run against a local build (`npm run build && npm run preview`) or the live site (`APP_URL=https://…/`).
Set `CHROME_PATH` if Chrome is not at the default Windows location.

| Script | Checks |
|---|---|
| `sponsor.mjs <outDir>` | builder → prediction → sponsor page → simulated gift → broken link → mobile layout |
| `cover.mjs <outDir> <strongImg> <weakImg>` | cover-photo upload switches to the photo model; score survives share/edit; removal reverts |
| `booster.mjs <outDir> <imagesDir> <photo_parity.json>` | free/unlocked limits, non-image skipped, browser scores vs Python (needs local fixture images from notebook 02) |
