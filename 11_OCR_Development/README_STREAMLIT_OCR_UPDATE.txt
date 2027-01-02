BTCUSD V10 — OCR update (2027-01-02)
==================================
Install into the existing GitHub repository root:
  11_OCR_Development/ocr_mobile_generalized_v3.py
  11_OCR_Development/mobile_api_recovery.py
All other source and supporting files from the deployment OCR folder are
included unchanged. The nested V10_OCR_Local_Test_Package is retained as
an older standalone test package, NOT the Streamlit app entry point.

1. Extract this ZIP. At the repository ROOT, upload the extracted
   11_OCR_Development folder, merging/replacing existing same-name paths.
   Do not upload the ZIP itself.
   Do not create 11_OCR_Development/11_OCR_Development.
2. Commit changes on main. Reboot the existing Streamlit app.
3. Refresh its analysis, upload three distinct BTCUSD screenshots,
   and analyze again. Use Current market validation for recent screenshots.
4. If validation fails, the error now prints build
   V10-mobile-linux-2027-01-02, timeframe, failed checks, and OCR candidates.
   Send a screenshot of that message for further troubleshooting.
   If the error remains the old generic text, confirm the active GitHub
   branch, deployed module path, updated folder and reboot.

Original root entry point:
  btcusd_research_app_v10_ocr_candidate.py
No changes to strategies, ML/DL checkpoints, app UI, dependencies,
validation thresholds, historical-only gate or trading authorization.

Tests: Linux Python 3.12 with installed Tesseract/OpenCV. All 36 of 36
required fields matched for the three Jan 1 supplied WebP screenshots;
three of three required pre-API validation checks passed (each screenshot).
The new independent OCR fallback reads image pixels, does not populate
missing price or countdown using guessed/header/clock values.
JPEG recompressions of those same three WebP images retained all six
price/countdown values, but two images failed other validation checks:
15M instrument read BTICUSD; 4H incomplete/inconsistent OHLC header.
Those conditions correctly remain blocked. These recompressions are
not the original full-resolution phone JPGs shown in the recording.
Delta API access, actual phone JPG bytes and deployed Streamlit behavior
were not verified here. Mobile ML/DL and recent-market trade generation
remain intentionally blocked by the original restrictions.
