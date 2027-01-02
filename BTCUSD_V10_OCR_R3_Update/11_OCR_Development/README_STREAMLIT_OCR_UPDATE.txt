BTCUSD V10 — tested OCR restoration update (R3 candidate)
========================================================
2027-01-02 | Python 3.12 Linux | Tesseract 5.5.0
Mobile build: V10-mobile-linux-2027-01-02-r3-candidate

INSTALL (existing repository only; do not delete the repository)
1. Extract the ZIP. It contains the folder 11_OCR_Development.
2. Open your existing GitHub repo, BTCUSD-Market-analyser, branch main.
3. Open the existing 11_OCR_Development folder. Select Add file > Upload files.
   Drag the CONTENTS of the extracted 11_OCR_Development folder into GitHub.
   Commit to main, replacing same-name files. Do not create a nested
   11_OCR_Development/11_OCR_Development folder or upload the ZIP itself.
   Alternatively open the repo root and drag the extracted folder itself.
   Do not delete unrelated original folders or files.
4. Confirm the active files are directly inside 11_OCR_Development:
   ocr_mobile_generalized_v3.py
   mobile_api_recovery.py
   desktop_targeted_recovery.py
   staging_ocr_worker.py
   unified_ocr_connector.py
   ocr_desktop_consolidated.py
   Do NOT keep older copies of these OCR modules at the repository root:
   root-level imports take precedence over the OCR folder.
   The existing nested V10_OCR_Local_Test_Package is not the active app.
5. Open https://share.streamlit.io/ > My apps > app three-dot menu > Reboot.
   Use the existing Python 3.12 deployment; no requirements change is needed
   if the tested base Linux requirements and packages.txt are already installed.
   Main file path: btcusd_research_app_v10_ocr_candidate.py
6. Refresh the app, clear retained screenshots and upload three distinct
   original Delta BTCUSD screenshots of the SAME layout (15M, 1H, 4H).
   Use Current market validation for recent screenshots. Do not mix datasets.

TESTED CHANGES
- Mobile: removes verified white padding at larger resolutions and recovers
  the misread price label with tight-crop grayscale and Otsu recognition.
  Requires agreement, valid ticks, and independently read header consistency;
  does not copy header price into the label.
- Desktop: bounded column-background recovery for missing OHLC values
  with the original OHLC candidate selector; recovers axis price and
  countdown from a common colored label, checking header, toolbar and clock.
- Includes previously missing desktop diagnostic consolidation module.
  That module is reference/diagnostic only, not newly activated trading code.
- Full active top-level OCR code and original digit template included.
  No older standalone V10_OCR_Local_Test_Package included; existing nested
  copies are not used by the root Streamlit entry point.
- Original app UI, strategy code, model weights, frozen policy, validation
  algorithms, registered fingerprints and historical inference guards retained.

TEST RESULTS
- Exact uncompressed failing 1H PNG: header 47811.5, axis 47811.5, timer 24:26.
  Before R2 axis 47511.5. R3 passes unchanged close_axis_match.
- Combined routing: 12/12 reference images passed numerical extraction
  (six mobile including original failing PNG, three desktop original PNG,
  three desktop WebP). OCR remains provisional pending API corroboration.
- Actual public Delta API: Dec 8 desktop and Jan 1 mobile validated against
  4096 completed candles each (23 checks each). Dec 13 mobile likewise passed
  actual historical API corroboration and 4096 candles with the bounded
  lookup evaluated at the screenshot's historical test date.
- 3 ML models and 10 DL heads loaded, 26 registered source files and 127
  registered model artifacts verified. Actual historical engine card rendered
  at 2026-12-06 08:00 UTC; historical synthetic direction fixtures passed
  engine tests. One synthetic setup correctly rejected by existing cover
  geometry safety check; no bypass.
- Streamlit local AppTest verified validation-only guard for mobile, current
  mode and post-registration desktop, and historical card from actual
  pre-registration data. No real order was placed or authorized.

LIMITS / EXPECTED BEHAVIOR
- This is a research deployment candidate, not a certified or live trading
  system. No automated execution. Mobile remains validation-only even
  when API corroboration succeeds; current market and post-registration
  data do not run the historical model. An analysis card may remain unavailable
  by design or for invalid geometry.
- Mobile date lookup searches only the current chart-local date and prior
  two dates. Old screenshots such as Dec 13 are reference OCR tests and
  ordinarily fail current metadata lookup. Do not spoof dates to pass.
- Resized/compressed/other layouts may still fail OCR; original screenshots
  are recommended. No guarantee of accuracy on unseen screenshots.
- Tested locally on Linux and against actual public API, not on your deployed
  Community Cloud instance. Cloud resource/time limits and API availability
  may differ. No changes to dependency pins, ML/DL models, root UI or strategies.
- If the old error still says legacy or r2, check main branch, path, module
  duplicates and reboot. For further debugging send the latest error and
  original screenshots in a ZIP (not individual compressed chat images).
- Keep repository and research data private if possible. Do not upload API
  keys, passwords, personal screenshot archives, journals or .env.
