# PlantGuard AI — GitHub Readiness & Security Audit Report

- **Audit Date:** 2026-12-24
- **Project:** PlantGuard AI — Multi-Crop Plant Leaf Disease Detection System (71 Classes, PyTorch EfficientNet-B0)
- **Audit Scope:** Full repository structure, secrets & credentials hygiene, `.gitignore` rules, `.env.example` template, dataset & model checkpoint handling, Git repository/history status, runtime integrity verification, and GitHub push readiness.
- **Safety Policy Enforced:** Zero original files deleted, zero local environment files modified or printed, zero datasets or weights altered, zero commits or pushes executed, zero Git history rewrites performed.

---

## 1. Final GitHub Readiness Verdict

### Verdict: **`READY TO PUSH`**

**Summary Justification (Post-Remediation):**
Every **Critical**, **High**, and **Medium** security and privacy finding from the initial audit has been fully remediated and independently verified:
- **Flask `SECRET_KEY` Remediated (`backend/app.py`):** Removed the hardcoded legacy secret literal, replaced with `_resolve_flask_secret_key()` reading `FLASK_SECRET_KEY` from the environment, **failing securely (`RuntimeError`) in production** (`FLASK_ENV=production`, `APP_ENV=production`, `ENV=production`, or `VERCEL=1`) when unset, and generating a safe ephemeral 64-hex `secrets.token_hex(32)` key in local development only (never hardcoded, never printed). Updated `.env.example` accordingly.
- **Local Windows Path Privacy Remediated:** Removed all personal Windows usernames and machine-specific absolute paths from `docs/doc_build/generate_diagrams.py`, `evaluation/evaluation_report.md`, and `COMPLETE_MODEL_DATASET_AUDIT.md` (and redacted the legacy `SECRET_KEY` literal quoted at `COMPLETE_MODEL_DATASET_AUDIT.md:296`), preserving 100% of technical findings and reproducibility.
- **Secrets & Privacy Protection:** `.env.local` (containing `VERCEL_OIDC_TOKEN`) remains untouched locally (`1,379 B`) and strictly ignored; `.vercel/` deployment IDs and `frontend/static/uploads/` (`23` local uploads including **2 photos with GPS EXIF metadata**) are strictly ignored.
- **Dataset & Size Protection:** Raw/processed datasets (`~7.12 GB`), backups (`92.15 MB`), and old baseline checkpoint (`15.92 MB`) are excluded. Total uploadable footprint is **`56.13 MB` across `85` eligible files**, with the largest file at **`15.93 MB`** (far below GitHub's `50 MB` warning and `100 MB` hard cap).
- **Zero Secrets / Zero History Exposure:** `0` staged files, `0` commits, `0` secrets or personal Windows paths across all `85` eligible files, and `100%` pass on syntax, fail-closed `SECRET_KEY`, Flask route, SHA-256 checksum, and EfficientNet-B0 71-class loading tests.

*(Note: Non-blocking optional documentation cleanup recommendations for `project.doc`, `project.docx.txt`, and `docs/doc_build/screenshots/` are recorded in Section 7.1 without deleting any files.)*

---

## 2. Project Structure Overview

A full non-destructive inspection of the workspace identified the following top-level layout:

| Path | Type | Files | Total Size | GitHub Disposition | Purpose |
| :--- | :---: | ---: | ---: | :---: | :--- |
| `api/` | Dir | 1 | `< 0.01 MB` | **Included** | Vercel Python WSGI entrypoint (`api/index.py`) |
| `backend/` (code + active model) | Dir | 10 | `15.96 MB` | **Included** | Flask REST API (`app.py`, `run.py`), EfficientNet-B0 inference (`model_engine.py`), training (`train_model.py`), active Epoch 8 weights & `class_names.json` |
| `backend/dataset/` | Dir | 28,315 | `6,565.72 MB` | **Excluded** | Immutable Phase 0 raw dataset (71 classes) |
| `backend/dataset_processed/` | Dir | 26,494+ | `711.23 MB` | **Excluded** | Cleaned leak-free training/val/test splits + lineage manifests |
| `backend/models/*_old*.pth` | File | 1 | `15.92 MB` | **Excluded** | Old baseline backup checkpoint (`plantguard_efficientnet_old_backup.pth`) |
| `backend/__pycache__/` | Dir | 4 | `< 0.1 MB` | **Excluded** | Python bytecode cache |
| `frontend/` (templates, CSS, JS) | Dir | 8 | `0.14 MB` | **Included** | 6 HTML5 templates, `style.css`, `script.js` |
| `frontend/static/uploads/` | Dir | 23 | `2.91 MB` | **Excluded** | Local user test leaf uploads (**2 files contain GPS EXIF tags**) |
| `training/` | Dir | 2 | `0.05 MB` | **Included** | `sampler.py` (`ClassBalancedEpochSampler`) & `train_colab.py` (cache excluded) |
| `evaluation/` | Dir | 10 | `2.72 MB` | **Included** | Baseline evaluation script, metrics JSON/CSV, report, and PNG charts |
| `docs/` | Dir | 42 | `37.01 MB` | **Included** | Final `PlantGuard_AI_Documentation.docx` (`9.20 MB`) + reproducible `doc_build/` assets |
| `baseline_backup/` | Dir | 4 | `19.53 MB` | **Excluded** | Private immutable Phase 0 backup weights & manifest |
| `dataset_duplicates_backup/` | Dir | 186 | `32.98 MB` | **Excluded** | Quarantined exact duplicate dataset images |
| `manual_review_queue/` | Dir | 783 | `39.64 MB` | **Excluded** | Local quarantined review images & CSV manifest |
| `.vercel/` | Dir | 2 | `< 0.01 MB` | **Excluded** | Local Vercel deployment linkage (`project.json`, `README.txt`) |
| `.env.local` | File | 1 | `1,379 B` | **Excluded** | Local environment secrets (`VERCEL_OIDC_TOKEN`) — untouched locally |
| `.env.example` | File | 1 | `1,150 B` | **Included** | Safe environment variable template (names & comments only) |
| Root files (`.gitignore`, `.vercelignore`, `requirements.txt`, `vercel.json`, `PlantGuard_FineTuning.ipynb`, `COMPLETE_MODEL_DATASET_AUDIT.md`, `GITHUB_READINESS_SECURITY_AUDIT.md`, `setup.bat`, `run.bat`, `project.doc`, `project.docx.txt`) | Files | 11 | `0.25 MB` | **Included** | Configuration, Colab notebook, audit docs, Windows launch scripts |

---

## 3. Files Protected by `.gitignore`

The existing `.gitignore` was preserved and expanded (never blindly overwritten) to add critical missing protections while keeping `training/`, `evaluation/`, `docs/`, `frontend/`, `api/`, and `backend/` source code intact.

### Rules Verified via `git check-ignore -v`

| Category | `.gitignore` Pattern(s) | Verified Ignored Target(s) | Status |
| :--- | :--- | :--- | :---: |
| Environment Secrets | `.env`, `.env.*`, `.env.local`, `!.env.example` | `.env.local` ignored; `.env.example` explicitly allowed | **PASS** |
| Private Keys & Certs | `*.pem`, `*.key`, `*.p12`, `*.pfx`, `*.crt`, `*.jks` | Blocks accidental key/certificate commits | **PASS** |
| Local Deployment Linkage | `.vercel/` | `.vercel/project.json`, `.vercel/README.txt` | **PASS** |
| Raw & Processed Datasets | `backend/dataset/`, `backend/dataset_processed/`, `dataset_processed.zip` | `54,809+` dataset files (`~7.12 GB`) | **PASS** |
| Private Backups & Queues | `baseline_backup/`, `dataset_duplicates_backup/`, `manual_review_queue/` | `973` backup/quarantined files (`92.15 MB`) | **PASS** |
| Backup Model Checkpoints | `backend/models/*_backup.pth`, `backend/models/*_old*.pth`, `*.ckpt`, `*.pth.tar`, `checkpoints/` | `backend/models/plantguard_efficientnet_old_backup.pth` (`15.92 MB`) | **PASS** |
| Runtime User Uploads | `frontend/static/uploads/*`, `!frontend/static/uploads/.gitkeep` | All `23` local test uploads (`2.91 MB`, incl. 2 GPS EXIF photos) | **PASS** |
| Python Caches & Envs | `__pycache__/`, `*.py[cod]`, `.venv/`, `venv/`, `.pytest_cache/`, `.ipynb_checkpoints/` | `backend/__pycache__/`, `training/__pycache__/` | **PASS** |
| IDE, Logs, DB, Temp, OS | `.vscode/`, `.idea/`, `*.log`, `*.sqlite*`, `*.db`, `*.tmp`, `*.bak`, `~$*.docx`, `.DS_Store`, `Thumbs.db` | Local editor/temp/lock artifacts | **PASS** |

---

## 4. Environment Variable Documentation (`.env.example`)

All source files were scanned for `os.environ` and `os.getenv` references. `.env.example` was created with variable names and safe defaults only (**zero real credentials**).

| Variable Name | Source Reference | Required? | Purpose & Post-Clone Configuration |
| :--- | :--- | :---: | :--- |
| `PORT` | `backend/run.py:24,26` | Optional | Local Flask HTTP port (defaults to `5000`; auto-increments if occupied). |
| `FLASK_ENV` | `backend/app.py:48` | Optional (`development` default) | Set to `production` on deployed servers to enforce fail-closed `FLASK_SECRET_KEY` validation. |
| `FLASK_SECRET_KEY` | `backend/app.py:43` | **Required in production** / Optional in local dev | Cryptographic Flask secret key; production startup raises `RuntimeError` if unset. Local dev auto-generates an ephemeral `secrets.token_hex(32)` key. |
| `PLANTGUARD_LOGO_SRC` | `docs/doc_build/generate_diagrams.py:23` | Optional (doc rebuild only) | Optional path override to regenerate `docs/doc_build/college_logo.png` (defaults to existing committed `college_logo.png`). |
| `SMTP_SERVER` | `backend/app.py:56` | Optional | Outgoing SMTP host for `/api/contact` email alerts (default `smtp.gmail.com`). |
| `SMTP_PORT` | `backend/app.py:57` | Optional | Outgoing SMTP TLS port (default `587`). |
| `SMTP_USERNAME` | `backend/app.py:58` | Optional | SMTP account email; leave blank to run contact form in console simulation mode. |
| `SMTP_PASSWORD` | `backend/app.py:59` | Optional | SMTP app password (NEVER commit; store only in local `.env` or deployment secrets). |
| `SMTP_USE_TLS` | `backend/app.py:60` | Optional | Enable STARTTLS encryption (`True` by default). |
| `SMTP_SENDER_EMAIL` | `backend/app.py:61` | Optional | Sender address shown in notification emails (defaults to `SMTP_USERNAME` or `noreply@plantguard.ai`). |
| `VERCEL` | `backend/app.py:23` | Platform-managed | Automatically set by Vercel serverless runtime to switch upload folder to OS temp dir. |
| `WERKZEUG_RUN_MAIN` | `backend/run.py:43` | Runtime-managed | Automatically set by Werkzeug auto-reloader to prevent opening duplicate browser tabs. |
| `VERCEL_OIDC_TOKEN` | `.env.local` (ignored) | Platform-managed | Local Vercel CLI OIDC token; never copy into `.env.example` or commit to Git. |

### Post-Clone Setup Instructions
1. Clone the repository and create a Python virtual environment (`python -m venv .venv`).
2. For full local PyTorch EfficientNet-B0 inference, install `pip install -r backend/requirements.txt` *(note: root `requirements.txt` is intentionally minimal for Vercel serverless deployments)*.
3. Copy `.env.example` to `.env` (or `.env.local`) and optionally fill in `SMTP_*` variables if live contact emails are desired; leaving `SMTP_USERNAME`/`SMTP_PASSWORD` blank runs contact notifications safely in local simulation mode.
4. Launch the web application locally with `python backend/run.py` (or `setup.bat` on Windows).

---

## 5. Sensitive Files & Potential Exposures Detected (Names Only — Zero Values Printed)

| Severity | File Path | Finding (Values Redacted) | Protection Status |
| :---: | :--- | :--- | :--- |
| **Critical** | `.env.local` | Contains `VERCEL_OIDC_TOKEN` (live Vercel OIDC bearer token). | **Protected** — Ignored by `.gitignore`; preserved untouched locally (`1,379 B`); never committed. |
| **High** | `.vercel/project.json` | Contains account/deployment identifiers (`projectId`, `orgId`, `projectName`). | **Protected** — Added `.vercel/` to `.gitignore`; never committed. |
| **High** | `frontend/static/uploads/` | Contains `23` local test photos; `2` files (`20260824_131039_Unknown_Disease_5.jpg`, `20260824_131108_Unknown_Disease_6.jpeg`) carry **embedded GPS EXIF metadata (Tag 34853)**, and `20261221_145323_IMG_4949.jpg` carries camera EXIF metadata. | **Protected** — Added `frontend/static/uploads/*` to `.gitignore`; preserved locally. |
| **Medium** | `backend/app.py` & `COMPLETE_MODEL_DATASET_AUDIT.md:296` | Previously contained a hardcoded Flask `SECRET_KEY` string literal. | **RESOLVED (2026-12-24)** — Loaded via `FLASK_SECRET_KEY` env var with fail-closed production check (`FLASK_ENV=production` / `VERCEL=1`) and ephemeral random dev fallback; literal redacted in audit doc. |
| **Low-Med** | `docs/doc_build/generate_diagrams.py`, `evaluation/evaluation_report.md`, `COMPLETE_MODEL_DATASET_AUDIT.md` | Previously contained absolute local Windows directory paths exposing the local OS username. | **RESOLVED (2026-12-24)** — Replaced with relative paths (`backend/...`, `<PROJECT_ROOT>`) and env-configurable `PLANTGUARD_LOGO_SRC`. Zero Windows username paths remain. |
| **Low** | `backend/run.py:46` & `backend/app.py:182` | Flask `debug=True` in local dev launcher and wildcard CORS (`Access-Control-Allow-Origin: *`). | **Acceptable Locally** — Restrict before internet-facing production hosting. |
| **Info** | `backend/app.py:50–52,61` | Placeholder project email strings (`admin1@plantguard.ai`, `support@plantguard.ai`, `agronomy-team@plantguard.ai`, `noreply@plantguard.ai`) and example comment on line 58. | **Safe** — Generic non-personal placeholder addresses; no real personal emails found. |

### Previously Tracked Sensitive Files & Git History Audit
- **Prior Git History:** Prior to this preparation, the workspace had **no `.git` directory** and **zero nested `.git` repositories**.
- **Previously Committed Secrets:** **None (`0` commits exist).** No `.env` files, tokens, passwords, or private keys exist in Git history, so **no destructive history rewrite (`git filter-repo` / BFG) is required**, and no credentials were exposed via Git history.
- **Local Git Initialization:** An empty local repository was initialized with `git init` strictly to verify `.gitignore` and `git status --short` natively. **Zero files have been staged (`git add`), committed (`git commit`), or pushed (`git push`).**
- **Credential Rotation Advisory:** Because `.env.local` (`VERCEL_OIDC_TOKEN`) was never committed or pushed, emergency rotation is not triggered by Git leakage; however, Vercel OIDC tokens expire automatically and should always stay confined to `.env.local`.

---

## 6. Dataset, Backup & Model Checkpoint Handling

| Asset / Directory | Size | Disposition | Rationale & Retrieval / Reproducibility Documentation |
| :--- | ---: | :---: | :--- |
| `backend/models/plantguard_efficientnet.pth` | `15.93 MB` | **Included (Approved)** | Active deployed Epoch 8 fine-tuned EfficientNet-B0 checkpoint (`16,700,341 B`, SHA-256 `0fe52773ec7b34472ed2afd1242dee6cf536324ffb235cdaa8ecfba068738d00`). Well under GitHub's `50 MB` warning and `100 MB` hard cap; enables immediate clone-and-run inference. *(Optional alternative: host on GitHub Releases and add `*.pth` to `.gitignore` if a zero-binary repo is preferred.)* |
| `backend/models/class_names.json` | `1.84 KB` | **Included (Approved)** | Canonical 71-class mapping required for inference (SHA-256 `e565fae2cbaa1c6b912dac7661b007f532ebb1c9b99c252ca653a59bc2787cc1`). |
| `backend/models/plantguard_efficientnet_old_backup.pth` | `15.92 MB` | **Excluded** | Redundant backup of pre-fine-tuning frozen baseline model; preserved untouched on local disk. |
| `backend/dataset/` | `6.41 GB` | **Excluded** | Original 28,315-image dataset; far exceeds GitHub limits. Preserved untouched locally. |
| `backend/dataset_processed/` | `711.23 MB` | **Excluded** | Cleaned 26,494-image dataset; stored separately on Google Drive for Colab training (`PlantGuard_FineTuning.ipynb` documents exact Drive path `/content/drive/MyDrive/PlantGuard_AI/dataset_processed.zip`). |
| `baseline_backup/` | `19.53 MB` | **Excluded** | Private Phase 0 safety backup (manifest contains absolute local machine paths + backup `.pth`). |
| `dataset_duplicates_backup/` | `32.98 MB` | **Excluded** | Quarantined duplicate images (185 files); not needed for GitHub. |
| `manual_review_queue/` | `39.64 MB` | **Excluded** | Local quarantined low-quality / ambiguous review images (782 files). |
| `training/sampler.py`, `training/train_colab.py`, `PlantGuard_FineTuning.ipynb` | `0.06 MB` | **Included (Approved)** | Complete reproducible training pipeline (`ClassBalancedEpochSampler` + Colab Tesla T4 script & notebook). |
| `docs/PlantGuard_AI_Documentation.docx` | `9.20 MB` | **Included (Approved)** | Complete Final Year Project documentation (`< 50 MB`). |
| `docs/doc_build/` (`diagrams/` + `screenshots/` + builder scripts) | `27.81 MB` | **Included (Review Optional)** | Reproducible documentation build pipeline and PNG assets (largest screenshot is `3.43 MB`, all well under `50 MB`). Optionally ignorable if you want a ~`28 MB` repo instead of `56.11 MB`. |
| `project.doc` & `project.docx.txt` | `0.08 MB` | **Included (Review Optional)** | Byte-for-byte identical legacy draft Markdown files (`42,873 B` each); consider reviewing or keeping only one if not needed. |

---

## 7. Files Approved vs. Excluded for GitHub

### Approved Eligible Summary (`git ls-files --others --exclude-standard`)
- **Total Eligible Files:** `85` files (`84` measured prior to writing this report + `GITHUB_READINESS_SECURITY_AUDIT.md`)
- **Total Eligible Payload:** `~56.13 MB` (`58.85 MB` / `56.13 MiB`) — **0 files exceed 50 MB**, **0 files exceed 100 MB**
- **Breakdown by Directory:**
  - `(root)`: `12` files (`0.26 MB`) — `.env.example`, `.gitignore`, `.vercelignore`, `COMPLETE_MODEL_DATASET_AUDIT.md`, `GITHUB_READINESS_SECURITY_AUDIT.md`, `PlantGuard_FineTuning.ipynb`, `project.doc`, `project.docx.txt`, `requirements.txt`, `run.bat`, `setup.bat`, `vercel.json`
  - `api/`: `1` file (`< 0.01 MB`) — `api/index.py`
  - `backend/`: `10` files (`15.96 MB`) — `app.py`, `model_engine.py`, `run.py`, `train_model.py`, `requirements.txt`, `run.bat`, `train.bat`, `models/.gitkeep`, `models/class_names.json`, `models/plantguard_efficientnet.pth`
  - `frontend/`: `8` files (`0.14 MB`) — `static/css/style.css`, `static/js/script.js`, and all `6` templates (`about.html`, `contact.html`, `faq.html`, `home.html`, `howitworks.html`, `workspace.html`)
  - `training/`: `2` files (`0.05 MB`) — `sampler.py`, `train_colab.py`
  - `evaluation/`: `10` files (`2.72 MB`) — `evaluate_model.py`, `evaluation_report.md`, `metrics_summary.json`, CSVs, and PNG charts
  - `docs/`: `42` files (`37.01 MB`) — `PlantGuard_AI_Documentation.docx` + `doc_build/` scripts, diagrams, and screenshots

### Excluded from GitHub (~`7.39 GB`, `~55,805+` Files Preserved Locally)
- `.env.local` (`1,379 B`)
- `.vercel/` (`2` files)
- `backend/dataset/` (`28,315` files, `6.41 GB`)
- `backend/dataset_processed/` (`26,494+` files, `711.23 MB`)
- `baseline_backup/` (`4` files, `19.53 MB`)
- `dataset_duplicates_backup/` (`186` files, `32.98 MB`)
- `manual_review_queue/` (`783` files, `39.64 MB`)
- `backend/models/plantguard_efficientnet_old_backup.pth` (`15.92 MB`)
- `frontend/static/uploads/` (`23` local uploads, `2.91 MB`)
- `backend/__pycache__/`, `training/__pycache__/` (`6` bytecode files)

### 7.1 Documentation Cleanup Assessment (Read-Only Review — Zero Files Deleted)

| File / Directory | Exact Size & Count | Content Inspection | Public GitHub Recommendation |
| :--- | :---: | :--- | :--- |
| `project.doc` | `42,873 B` (`1` file) | Plain UTF-8 Markdown text misnamed with `.doc` extension; byte-for-byte identical to `project.docx.txt`. Contains outdated early draft notes (e.g., "~5.3M parameters", claims images are deleted after analysis) superseded by `docs/PlantGuard_AI_Documentation.docx` and `COMPLETE_MODEL_DATASET_AUDIT.md`. | **Not Recommended for Public Repo** — Superseded duplicate draft. Manually archive outside Git or add `project.doc` to `.gitignore` if you want to avoid conflicting specs. |
| `project.docx.txt` | `42,873 B` (`1` file) | Exact byte-for-byte duplicate of `project.doc`. | **Not Recommended for Public Repo** — Redundant draft copy. Manually archive or exclude before committing if not needed. |
| `docs/doc_build/screenshots/` | `18.14 MB` (`6` PNGs, `2.71–3.43 MB` each) | High-resolution raw captures of the live PlantGuard AI UI (`01_home_hero.png` – `06_contact_section.png`). Already embedded inside `docs/PlantGuard_AI_Documentation.docx` and composited into `docs/doc_build/diagrams/fig_6_2..6_6*.png`, representing **32.3%** of total repo size (`56.13 MB`). | **Optional — Keep for Reproducibility OR Exclude for Leaner Repo** — Safe to keep (all `< 3.5 MB`, no secrets/EXIF) if you want `docs/doc_build/build_plantguard_docx.py` to rebuild cleanly from source or link screenshots in a future `README.md`; optionally add `docs/doc_build/screenshots/` to `.gitignore` if you prefer a leaner `~38 MB` repo. |

---

## 8. Security & Non-Destructive Integrity Verification Results (Post-Remediation)

| Check | Method | Actual Verified Result | Status |
| :--- | :--- | :--- | :---: |
| `.gitignore` Rule Enforcement | `git check-ignore -q` on 11 ignored + 8 allowed paths | `11/11` sensitive/dataset/backup/upload/cache paths ignored; `8/8` core source/model/`.env.example` files allowed | **PASS** |
| Full Secret & Privacy Scan | Regex + `.env.local` value scan across all `85` eligible files | `0` API keys/JWTs/passwords, `0` hardcoded `SECRET_KEY`, `0` `.env.local` leaks, `0` personal Windows username paths | **PASS** |
| Git Staging & History Audit | `git status --short` + `git diff --cached` | `0` staged files, `0` commits, `85` clean eligible untracked files | **PASS** |
| GitHub File Size Limits | Exact byte audit across all `85` eligible files | Total `56.13 MB`; largest file `backend/models/plantguard_efficientnet.pth` (`15.93 MB < 50 MB`); `0` files `>= 50 MB` | **PASS** |
| Python Syntax Integrity | `ast.parse()` across all `9` core + doc-build `.py` files | `9 / 9` modules parse cleanly (`api/index.py`, `backend/*.py`, `training/*.py`, `evaluation/evaluate_model.py`, `docs/doc_build/generate_diagrams.py`) | **PASS** |
| Flask `SECRET_KEY` Security Tests | Isolated subprocess tests (`FLASK_ENV=production`, `VERCEL=1`, dev mode) | Production fails securely (`RuntimeError`) when `FLASK_SECRET_KEY` is unset; boots cleanly when set; dev mode auto-generates ephemeral 64-hex random key | **PASS** |
| Protected File & Weight Integrity | SHA-256 comparison against immutable Phase 0 / Epoch 8 baselines | `4 / 4` hashes identical (`plantguard_efficientnet.pth`, `plantguard_efficientnet_old_backup.pth`, `class_names.json`, `train_model.py`); `.env.local` untouched (`1,379 B`) | **PASS** |
| Flask Smoke & EfficientNet-B0 Load | Flask `test_client()` + `PlantDiseaseEngine.load_model()` + forward pass | `8 / 8` GET routes HTTP `200`; invalid `POST /api/contact` HTTP `400`; EfficientNet-B0 loaded (`TORCH_AVAILABLE=True`, `71` classes, `360` keys, `4,098,499` params, finite `(1, 71)` logits) | **PASS** |

---

## 9. Remaining Low-Impact Risks & Production Hosting Notes

All Critical, High, and Medium GitHub upload blockers are **resolved**. Only standard deployment/hygiene notes remain:

1. **[Production Hosting Note — Low] Set `FLASK_SECRET_KEY` in Cloud Dashboard:** When deploying to Vercel (`VERCEL=1`) or any production host (`FLASK_ENV=production`), configure `FLASK_SECRET_KEY` in your hosting platform's Environment Variables panel — the app now intentionally fails fast on startup if missing.
2. **[Production Hosting Note — Low] Local Dev Server & CORS:** Never expose `backend/run.py` (`debug=True`) directly to the public internet (use a WSGI server such as Gunicorn/Waitress/Vercel), and restrict `Access-Control-Allow-Origin` in `backend/app.py:208` from `*` to your deployed domain if hosting publicly.
3. **[Optional Hygiene — Info] Draft Files & README:** Review Section 7.1 regarding `project.doc` / `project.docx.txt` and `docs/doc_build/screenshots/`, and optionally add a root `README.md` noting `backend/requirements.txt` (local PyTorch) vs. root `requirements.txt` (Vercel serverless).

---

## 10. Exact Manual Git Commands (Execute Only After Your Review)

```powershell
# 1. Verify working tree status (confirm NO .env.local, NO .vercel/, NO datasets/, NO uploads/)
git status --short

# 2. Configure your main branch cleanly
git branch -M main

# 3. Stage all approved project files
git add .

# 4. Double-check the exact staged file list BEFORE committing
git status --short

# 5. Create the initial commit
git commit -m "Initial commit: PlantGuard AI (71-class EfficientNet-B0 web app, training pipeline & audit)"

# 6. Connect your GitHub repository and push
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```
