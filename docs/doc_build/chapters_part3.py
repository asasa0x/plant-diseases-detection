"""
PlantGuard AI FYP Documentation — Part 3:
  - Chapter 7: Fifth Deliverable — Software Testing (IEEE Std 829-1998, 7.1 – 7.9)
    with a single consolidated Final Approvals sign-off at 7.9.8 (no duplicate approvals,
    no code/pseudocode blocks, and no appendices after Chapter 7).
"""

from doc_helpers import (
    HEX_PRIMARY, HEX_SECONDARY, HEX_ZEBRA, HEX_CRIT_ROW, HEX_WARN_BG,
    add_chapter, add_h2, add_h3, add_para, add_bullets,
    add_styled_table, add_callout,
)

MEMBERS_STR = "Huma Mumtaz, Mahnoor Nadeem & Sahil Azhar"
SUPERVISOR_STR = "Hafiz Muhammad Imran"


# ==============================================================================
# CHAPTER 7: FIFTH DELIVERABLE — SOFTWARE TESTING (IEEE Std 829-1998)
# ==============================================================================
def build_chapter_7(doc):
    add_chapter(doc, "Chapter 7: Fifth Deliverable — Software Testing")

    add_h2(doc, "7.1 Introduction")
    add_para(
        doc,
        "Rigorous software and machine learning verification is essential to guarantee that PlantGuard AI performs "
        "dependably across real-world leaf photographs, rotated smartphone uploads, invalid files, and all 71 "
        "disease classes. Testing in this chapter conforms strictly to IEEE Std 829-1998 (Standard for Software "
        "Test Documentation), spanning Unit, Integration, System, and User Acceptance testing across eight formal "
        "deliverables: Test Plan (PG-TP-001), Test Design Specification (PG-TDS-001), Test Case Specifications "
        "(PG-TC-001 – PG-TC-010), Test Procedure Specification (PG-TPS-001), Test Item Transmittal Report "
        "(PG-TITR-001), Test Log (PG-TL-001), Test Incident Reports (PG-TIR-001 & PG-TIR-002), and Test Summary "
        "Report (PG-TSR-001)."
    )

    # ------------------------------------------------------------------
    # 7.2 TEST PLAN (7.2.1 – 7.2.15; single consolidated Final Approvals at 7.9.8)
    # ------------------------------------------------------------------
    add_h2(doc, "7.2 Test Plan")

    add_h3(doc, "7.2.1 Test Plan Identifier")
    add_styled_table(
        doc,
        ["Field", "Detail"],
        [
            ["Identifier", "PG-TP-001"],
            ["Project", "PlantGuard AI — Multi-Crop Plant Leaf Disease Detection System"],
            ["Version", "1.0 (Epoch 8 Fine-Tuned Release)"],
            ["Date", "December 2026"],
            ["Prepared By", MEMBERS_STR],
        ],
        col_widths=[1.75, 4.80],
        caption="Table 7.1: Test Plan Identifier (PG-TP-001)",
    )

    add_h3(doc, "7.2.2 Introduction")
    add_para(
        doc,
        "PG-TP-001 establishes the testing scope, methodology, pass/fail criteria, schedules, environments, and "
        "contingency rules for PlantGuard AI Version 1.0. Because diagnostic errors or preprocessing mismatches "
        "directly undermine agricultural utility, verification encompasses both traditional web software modules "
        "(Flask APIs, validation, UI rendering) and deep learning inference integrity (strict 360-key loading, "
        "EXIF/224x224 parity, balanced label parsing, and independent 3,619-image test evaluation)."
    )

    add_h3(doc, "7.2.3 Test Items")
    add_styled_table(
        doc,
        ["#", "Test Item", "Version", "Description"],
        [
            ["1", "EfficientNet-B0 Weights & Taxonomy", "Epoch 8 (1.0)", "backend/models/plantguard_efficientnet.pth (16,700,341 B) and class_names.json (71 classes)."],
            ["2", "Preprocessing & EXIF Module", "1.0", "PlantDiseaseEngine.preprocess_image(): ImageOps.exif_transpose(), RGB, Resize((224,224)), ImageNet norm."],
            ["3", "Label Parser & Treatment Engine", "1.0", "PlantDiseaseEngine._parse_class_name() (balanced parenthesis scan) and analyze_leaf()."],
            ["4", "Flask REST API Controller", "1.0", "backend/app.py routes: POST /api/predict, POST /api/contact, GET /api/stats, GET/DELETE /api/history."],
            ["5", "Upload Security & Validation", "1.0", "allowed_file(), secure_filename(), 16 MB MAX_CONTENT_LENGTH, and HTTP 400 error traps."],
            ["6", "Responsive SPA Frontend", "1.0", "frontend/templates/*.html, style.css, script.js (drag-drop, FileReader, progress bar, Top-3, toasts)."],
            ["7", "ClassBalancedEpochSampler", "1.0", "training/sampler.py (K=280, 19,880 samples/epoch, deterministic fairness verification)."],
            ["8", "Complete PlantGuard AI System", "1.0", "End-to-end integrated web application and untouched 3,619-image independent test dataset."],
        ],
        col_widths=[0.40, 1.85, 0.90, 3.40],
        caption="Table 7.2: PlantGuard AI Test Items Inventory",
        center_cols=[0, 2],
        font_size=8.6,
    )

    add_h3(doc, "7.2.4 Features to Be Tested")
    add_bullets(doc, [
        "Strict weights_only=True / strict=True loading of plantguard_efficientnet.pth (360 keys, 71 output logits) and SHA-256 checksum verification.",
        "Exact preprocessing parity with Colab fine-tuning: ImageOps.exif_transpose(), RGB conversion, Resize((224,224)), and ImageNet normalization.",
        "Balanced nested-parenthesis label parsing across all 71 labels in class_names.json.",
        "Valid multi-crop leaf classification (JPG, JPEG, PNG, WEBP, BMP <= 16 MB) and confidence/Top-3 rendering.",
        "Graceful rejection (HTTP 400) of unsupported formats, corrupted/truncated image bytes, and missing files.",
        "Closed-set Unknown Disease (index 57) behavior and difficult intra-crop Pumpkin/Rice classification cases.",
        "REST API liveness and session telemetry (GET /api/stats, GET/DELETE /api/history) plus contact validation (POST /api/contact).",
        "Independent generalization accuracy and Macro F1 across all 3,619 untouched test images.",
    ])

    add_h3(doc, "7.2.5 Features Not to Be Tested")
    add_styled_table(
        doc,
        ["Excluded Component", "Rationale for Exclusion"],
        [
            ["PyTorch / Torchvision Core Internals", "Upstream tensor autograd and CUDA kernels are maintained and unit-tested by the PyTorch Foundation; only PlantGuard integration is verified."],
            ["Browser Rendering Engines", "Internal Blink/Gecko/WebKit layout engines are third-party software outside project scope."],
            ["External SMTP Carrier Delivery", "External mail provider spam filtering beyond TLS SMTP handshakes (or dev simulation logs) is outside localhost test boundaries."],
            ["Physical Server Hardware / OS", "Host Windows/Linux kernels and Google Colab hypervisor infrastructure are assumed operational."],
        ],
        col_widths=[2.10, 4.45],
        caption="Table 7.3: Features Excluded from Project Test Scope",
        font_size=8.8,
    )

    add_h3(doc, "7.2.6 Approach")
    add_para(
        doc,
        "Testing progresses through four structured levels: (1) Unit Testing of isolated Python functions (sampler "
        "invariants, _parse_class_name across 71 labels, EXIF transpose & tensor shapes, allowed_file validation); "
        "(2) Integration Testing across Flask endpoints, PlantDiseaseEngine singleton caching, and JSON contracts; "
        "(3) System & ML Evaluation Testing across the complete 3,619-image untouched test split on Tesla T4 GPU "
        "and end-to-end local browser workflows; and (4) User Acceptance Testing with representative agricultural "
        "evaluators reviewing usability, speed, and diagnostic clarity."
    )

    add_h3(doc, "7.2.7 Item Pass / Fail Criteria")
    add_styled_table(
        doc,
        ["Test Item", "Objective Pass Criterion"],
        [
            ["Model Checkpoint Integrity", "Exact SHA-256 match (0fe527...8d00), 360/360 strict keys loaded, finite 71-class logits."],
            ["Preprocessing & EXIF Parity", "Exact Resize((224,224)) + ImageOps.exif_transpose(); zero mismatch vs. Colab evaluation."],
            ["71-Label Taxonomy Parser", "0 unbalanced parenthesis strings across all 71 labels in class_names.json."],
            ["Independent Test Generalization", "Test Accuracy >= 90.0% and Macro F1 >= 0.90 on untouched 3,619-image test split (Achieved: 96.96% / 0.9696)."],
            ["Upload & Error Handling", "Valid images return HTTP 200 JSON; invalid/corrupted uploads return HTTP 400 without server crash."],
            ["API Telemetry & Contact", "GET /api/stats, GET/DELETE /api/history, and POST /api/contact return valid JSON statuses."],
            ["End-to-End Smoke Suite", "100% pass across representative multi-crop test samples with zero unresolved critical incidents."],
        ],
        col_widths=[1.95, 4.60],
        caption="Table 7.4: Item-Level Pass / Fail Criteria",
        font_size=8.6,
    )

    add_h3(doc, "7.2.8 Suspension Criteria and Resumption Requirements")
    add_para(
        doc,
        "Testing is suspended immediately if the model checkpoint fails strict loading, if PyTorch falls back "
        "unintentionally to the MD5 stub locally, if preprocessing diverges from training transforms, or if an "
        "unhandled server crash blocks test progression. Execution resumes only after root-cause remediation is "
        "committed, SHA-256 integrity is re-verified, and all impacted test cases are re-executed from scratch."
    )

    add_h3(doc, "7.2.9 Test Deliverables")
    add_bullets(doc, [
        "Test Plan (PG-TP-001) & Test Design Specification (PG-TDS-001)",
        "Test Case Specifications (PG-TC-001 through PG-TC-010)",
        "Test Procedure Specification (PG-TPS-001) & Test Item Transmittal Report (PG-TITR-001)",
        "Test Log (PG-TL-001), Test Incident Reports (PG-TIR-001 & PG-TIR-002), and Test Summary Report (PG-TSR-001)",
        "Automated Read-Only Verification Logs & Independent 3,619-Image Colab Test Evaluation Reports",
    ])

    add_h3(doc, "7.2.10 Testing Tasks")
    add_styled_table(
        doc,
        ["#", "Testing Task", "Dependency", "Required Skill", "Days"],
        [
            ["1", "Verify untouched 3,619-image test split & baseline checksums", "Dataset Phase 6 complete", "Python / Data QA", "2"],
            ["2", "Execute Colab independent test evaluation (Epoch 8)", "Task 1 & Fine-Tuning", "PyTorch / CUDA", "1"],
            ["3", "Execute unit tests (sampler, EXIF, Resize(224), 71-label parser)", "Backend implementation", "Python / PIL", "3"],
            ["4", "Execute integration & API tests (/api/predict, /stats, /history, /contact)", "Task 3", "Flask / REST", "2"],
            ["5", "Execute browser UI, responsiveness & error-handling system tests", "Task 4", "Web QA / DevTools", "2"],
            ["6", "Remediate logged incidents (PG-TIR-001, PG-TIR-002) & regression test", "Tasks 3–5", "Python / PyTorch", "2"],
            ["7", "Conduct User Acceptance Testing & compile PG-TSR-001 summary", "Task 6", "Team & Supervisor", "2"],
        ],
        col_widths=[0.35, 2.85, 1.35, 1.30, 0.70],
        caption="Table 7.5: Testing Tasks and Effort Allocation (14 Days Total)",
        center_cols=[0, 4],
        font_size=8.5,
    )

    add_h3(doc, "7.2.11 Environmental Needs")
    add_styled_table(
        doc,
        ["Category", "Verified Test Environment Specification"],
        [
            ["Local Inference Host", "Windows 10/11, Python 3.14.7, PyTorch 2.13.0+cpu, Torchvision 0.28.0+cpu, Flask >= 3.0, Pillow 12.2.0, scikit-learn 1.9.1."],
            ["Cloud GPU Test Host", "Google Colab Ubuntu runtime with NVIDIA Tesla T4 GPU (16 GB VRAM), CUDA AMP."],
            ["Web Server & Storage", "Local Flask WSGI server (http://127.0.0.1:5000 via backend/run.py); stateless in-memory scan_history & local uploads/ (no SQL database required)."],
            ["Client Browsers", "Google Chrome, Microsoft Edge, and responsive mobile viewport simulation via Chrome DevTools."],
            ["Verification Tooling", "Read-only Python verification harnesses (python -B), SHA-256 file auditing, and Flask test client."],
        ],
        col_widths=[1.70, 4.85],
        caption="Table 7.6: Hardware and Software Test Environment",
        font_size=8.6,
    )

    add_h3(doc, "7.2.12 Responsibilities")
    add_styled_table(
        doc,
        ["Role", "Testing Responsibility"],
        [
            [f"Project Team ({MEMBERS_STR})", "Author IEEE 829 artifacts, execute unit/integration/system/Colab test runs, log and resolve defects, and verify regression passes."],
            [f"FYP Supervisor ({SUPERVISOR_STR})", "Review test plan and defect resolutions, audit honest test-set generalization results, and sign off final approvals."],
            ["Acceptance Evaluators", "Test web interface usability with sample crop leaf photos and validate diagnostic clarity and responsiveness."],
        ],
        col_widths=[2.15, 4.40],
        caption="Table 7.7: Testing Roles and Responsibilities",
        font_size=8.8,
    )

    add_h3(doc, "7.2.13 Staffing and Training Needs")
    add_para(
        doc,
        "Team members possess required expertise in Python, PyTorch inference debugging, Pillow EXIF handling, Flask "
        "REST API testing, and scikit-learn classification reporting. Acceptance testers require only a two-minute "
        "walkthrough of the drag-and-drop workspace and confidence bar interpretation."
    )

    add_h3(doc, "7.2.14 Schedule")
    add_styled_table(
        doc,
        ["Testing Milestone", "Start", "End", "Duration (Days)"],
        [
            ["Test split & checksum verification", "Week 27, Day 1", "Week 27, Day 2", "2"],
            ["Colab 3,619-image Epoch 8 test evaluation", "Week 27, Day 3", "Week 27, Day 3", "1"],
            ["Backend unit testing (preprocessing, parser, sampler)", "Week 27, Day 4", "Week 28, Day 1", "3"],
            ["Flask API & frontend integration testing", "Week 28, Day 2", "Week 28, Day 5", "4"],
            ["Defect remediation (PG-TIR-001/002) & regression", "Week 29, Day 1", "Week 29, Day 2", "2"],
            ["User Acceptance Testing & PG-TSR-001 sign-off", "Week 29, Day 3", "Week 29, Day 4", "2"],
        ],
        col_widths=[2.65, 1.30, 1.30, 1.30],
        caption="Table 7.8: Detailed Testing Schedule (Weeks 27–29, 14 Days Total)",
        center_cols=[1, 2, 3],
        font_size=8.6,
    )

    add_h3(doc, "7.2.15 Risks and Contingencies")
    add_styled_table(
        doc,
        ["Testing Risk", "Severity", "Contingency Plan"],
        [
            ["Training-vs-deployment preprocessing drift", "High", "Enforce direct numerical parity tests comparing model_engine.py output against direct Colab Resize((224,224)) inference (caught & fixed in PG-TIR-001)."],
            ["Nested-parenthesis taxonomy corruption in UI", "Medium", "Automate balanced-parenthesis verification across all 71 labels in class_names.json (caught & fixed in PG-TIR-002)."],
            ["Silent activation of MD5 fallback if torch fails", "High", "Verify TORCH_AVAILABLE=True and _model is EfficientNet on startup smoke checks before deployment."],
            ["Intra-crop confusion on Pumpkin & Rice leaves", "Medium", "Report exact weakest-10 class test F1 metrics transparently and display Top-3 probabilistic alternatives to users."],
        ],
        col_widths=[2.15, 0.85, 3.55],
        caption="Table 7.9: Testing Risks and Mitigation Contingencies",
        center_cols=[1],
    )

    # ------------------------------------------------------------------
    # 7.3 TEST DESIGN SPECIFICATION
    # ------------------------------------------------------------------
    add_h2(doc, "7.3 Test Design Specification")
    add_h3(doc, "7.3.1 Identifier")
    add_para(doc, "PG-TDS-001 — PlantGuard AI Web Application Version 1.0 Test Design Specification.")

    add_h3(doc, "7.3.2 Features to Be Tested and Design Approach")
    add_styled_table(
        doc,
        ["#", "Feature", "Testing Technique", "Design Rationale"],
        [
            ["1", "Multi-Crop Leaf Classification", "Black-box & Accuracy Benchmark", "Verify Epoch 8 EfficientNet-B0 predictions across diverse test splits and full 3,619-image test evaluation."],
            ["2", "Upload & Format Validation", "Equivalence Partitioning & Negative Testing", "Test valid JPG/PNG/WEBP/BMP, unsupported .pdf/.txt, zero-byte/corrupt files, and >16 MB boundaries."],
            ["3", "EXIF & Resize(224,224) Pipeline", "White-box Parity Verification", "Verify ImageOps.exif_transpose() orientation handling and exact tensor parity with Colab evaluation."],
            ["4", "71-Label Parenthesis Parser", "Exhaustive Boundary Testing", "Execute _parse_class_name() over all 71 class_names.json entries, asserting zero unbalanced outputs."],
            ["5", "Unknown Disease & Weak Classes", "Domain Edge-Case Testing", "Inspect closed-set index 57 behavior and intra-crop Pumpkin/Rice test specimens transparently."],
            ["6", "REST Telemetry & Contact API", "API Integration Testing", "Verify GET /api/stats, GET/DELETE /api/history, and POST /api/contact JSON responses."],
        ],
        col_widths=[0.35, 1.65, 1.55, 3.00],
        caption="Table 7.10: Test Design Feature Coverage and Techniques (PG-TDS-001)",
        center_cols=[0],
    )

    add_h3(doc, "7.3.3 Pass / Fail Criteria (Design Level)")
    add_para(
        doc,
        "Design-level testing succeeds when 100% of the 16 requirements (Table 3.5) map to passing test cases, "
        "all 71 class labels pass balanced parsing, independent test accuracy and Macro F1 exceed 90.0%, and every "
        "discovered defect is documented in an Incident Report, repaired, and confirmed via regression retesting."
    )

    # ------------------------------------------------------------------
    # 7.4 TEST CASE SPECIFICATION (PG-TC-001 – PG-TC-010)
    # ------------------------------------------------------------------
    add_h2(doc, "7.4 Test Case Specification")
    add_para(
        doc,
        "Ten self-contained test cases (PG-TC-001 through PG-TC-010) derived from PG-TDS-001 cover all critical "
        "functional, edge-case, sampler fairness, UI responsiveness, and inference behaviors of PlantGuard AI."
    )

    test_cases = [
        ("Table 7.11: Test Case PG-TC-001 — Valid Multi-Crop Leaf Classification", [
            ["Identifier", "PG-TC-001"],
            ["Feature Under Test", "End-to-end EfficientNet-B0 classification via PlantDiseaseEngine.analyze_leaf() and POST /api/predict"],
            ["Input", "Untouched test leaf images: Yellow (Sugarcane)_11.jpg (243x512) and Algal Leaf Spot (Jackfruit)_14.jpg (256x256)."],
            ["Expected Output", "HTTP 200 JSON returning exact crop/disease match, status='Infected', confidence >= 90%, 3 ranked top_predictions, and actionable treatment text."],
            ["Environment", "Local Flask + PyTorch CPU runtime with Epoch 8 plantguard_efficientnet.pth (strict=True)."],
            ["Procedure", "Upload image -> verify EXIF + Resize((224,224)) -> execute forward pass -> compare parsed crop/disease against ground-truth folder."],
            ["Inter-Case Dependency", "None."],
        ]),
        ("Table 7.12: Test Case PG-TC-002 — Invalid Extension & Corrupted File Rejection", [
            ["Identifier", "PG-TC-002"],
            ["Feature Under Test", "Upload validation (allowed_file) and PIL decode error trapping"],
            ["Input", "(a) Unsupported document sample.pdf; (b) Corrupted 0-byte or random-byte fake.jpg."],
            ["Expected Output", "(a) Rejected with HTTP 400 ('Unsupported file format'); (b) Rejected with HTTP 400 ('Image analysis failed: Unable to decode image file'); server remains healthy."],
            ["Environment", "Flask /api/predict endpoint and browser Workspace dropzone."],
            ["Procedure", "Submit invalid extension and corrupted JPEG -> inspect HTTP status code, JSON error field, and UI toast message."],
            ["Inter-Case Dependency", "None."],
        ]),
        ("Table 7.13: Test Case PG-TC-003 — Nested-Parenthesis Label Parsing (All 71 Classes)", [
            ["Identifier", "PG-TC-003"],
            ["Feature Under Test", "PlantDiseaseEngine._parse_class_name() across all 71 entries in class_names.json"],
            ["Input", "All 71 labels including Northern Leaf Blight (Corn (maize)), Powdery mildew (Cherry (including sour)), Haunglongbing (Citrus greening) (Orange), Leaf blight (Isariopsis Leaf Spot) (Grape), and Unknown Disease."],
            ["Expected Output", "Zero unbalanced parenthesis outputs; crop='Corn (maize)' / disease='Northern Leaf Blight'; crop='Cherry (including sour)' / disease='Powdery mildew'; crop='Orange' / disease='Haunglongbing (Citrus greening)'."],
            ["Environment", "Python unit test harness invoking PlantDiseaseEngine._parse_class_name()."],
            ["Procedure", "Iterate all 71 labels -> assert balanced parentheses in crop and disease -> run smoke inference on nested-parenthesis test samples."],
            ["Inter-Case Dependency", "None."],
        ]),
        ("Table 7.14: Test Case PG-TC-004 — EXIF Phone Photo Rotation & Resize(224,224) Alignment", [
            ["Identifier", "PG-TC-004"],
            ["Feature Under Test", "ImageOps.exif_transpose() and Resize((224, 224)) training-inference alignment"],
            ["Input", "Portrait/EXIF-tagged leaf image (e.g., Yellow (Sugarcane)_11.jpg, 243x512) and EXIF Orientation=6 test image."],
            ["Expected Output", "EXIF rotation applied prior to RGB conversion; tensor matches direct Colab Resize((224,224)) transform with max abs diff = 0.0; Yellow (Sugarcane) confidence matches 98.6%."],
            ["Environment", "Local PyTorch CPU harness comparing PlantDiseaseEngine.preprocess_image() vs. Colab reference transform."],
            ["Procedure", "Compute tensor via engine and direct Colab transform -> assert exact tensor equality and identical softmax probabilities."],
            ["Inter-Case Dependency", "PG-TC-001."],
        ]),
        ("Table 7.15: Test Case PG-TC-005 — Closed-Set Unknown Disease (Index 57) Handling", [
            ["Identifier", "PG-TC-005"],
            ["Feature Under Test", "Classification and UI warning behavior for class index 57 ('Unknown Disease')"],
            ["Input", "Samples from backend/dataset_processed/test/Unknown Disease/."],
            ["Expected Output", "Model predicts class index 57 -> _parse_class_name returns crop='Unknown', disease='Unknown Disease', status='Infected' (deliberate cautionary warning), accompanied by Top-3 alternatives."],
            ["Environment", "Local PlantDiseaseEngine and Colab 3,619-image test evaluation."],
            ["Procedure", "Run analyze_leaf() on Unknown Disease test samples -> verify JSON fields, non-empty treatment warning, and top_predictions structure."],
            ["Inter-Case Dependency", "PG-TC-001, PG-TC-003."],
        ]),
        ("Table 7.16: Test Case PG-TC-006 — Intra-Crop Difficult Edge Cases (Pumpkin & Rice)", [
            ["Identifier", "PG-TC-006"],
            ["Feature Under Test", "Model discrimination on historically hardest intra-crop disease classes"],
            ["Input", "Untouched test split subsets for Pumpkin (Bacterial Leaf Spot, Powdery Mildew, Downy Mildew, Healthy Leaf) and Rice (Healthy, Hispa, LeafBlast)."],
            ["Expected Output", "Overall test Macro F1 >= 0.90; weakest class F1 accurately measured and documented without fabrication (actual lowest: Bacterial Leaf Spot (Pumpkin) 0.7573, Healthy (Rice) 0.7586, Hispa (Rice) 0.7692)."],
            ["Environment", "Google Colab Tesla T4 GPU running full 3,619-image test split evaluation."],
            ["Procedure", "Evaluate Epoch 8 checkpoint across all 3,619 test images -> generate per-class Precision, Recall, F1, and support table."],
            ["Inter-Case Dependency", "PG-TC-001."],
        ]),
        ("Table 7.17: Test Case PG-TC-007 — API Liveness, Telemetry & Session History Endpoints", [
            ["Identifier", "PG-TC-007"],
            ["Feature Under Test", "GET /api/stats, GET /api/history, DELETE /api/history/<id>, DELETE /api/history/clear"],
            ["Input", "Sequential HTTP calls before and after a successful POST /api/predict scan."],
            ["Expected Output", "GET /api/stats returns HTTP 200 with incremented db_scans and healthy/infected counts; GET /api/history includes latest ScanRecord; DELETE removes specified record or returns HTTP 404 for unknown ID."],
            ["Environment", "Local Flask server (http://127.0.0.1:5000)."],
            ["Procedure", "Call GET /api/stats -> POST leaf scan -> call GET /api/history -> verify record fields -> call DELETE /api/history/1 -> confirm deletion."],
            ["Inter-Case Dependency", "PG-TC-001."],
        ]),
        ("Table 7.18: Test Case PG-TC-008 — Contact Inquiry Validation & Dispatch", [
            ["Identifier", "PG-TC-008"],
            ["Feature Under Test", "POST /api/contact validation and SMTP / simulation email dispatch"],
            ["Input", "(a) Missing message field; (b) Valid JSON {name, email, message}."],
            ["Expected Output", "(a) HTTP 400 ('All fields are required'); (b) HTTP 200 ('Message dispatched and forwarded to team successfully') with SMTP delivery or dev simulation output."],
            ["Environment", "Flask /api/contact route and frontend contact.html form."],
            ["Procedure", "Submit blank form -> verify client/server validation -> submit valid inquiry -> verify HTTP 200 and success banner."],
            ["Inter-Case Dependency", "None."],
        ]),
        ("Table 7.19: Test Case PG-TC-009 — ClassBalancedEpochSampler Determinism & Fairness", [
            ["Identifier", "PG-TC-009"],
            ["Feature Under Test", "training/sampler.py ClassBalancedEpochSampler (K=280 across 71 classes, 19,248 train images)"],
            ["Input", "10-epoch dry-run using base_seed=42 across all 71 training classes (41 minority, 14 exact, 16 majority)."],
            ["Expected Output", "Exactly 19,880 samples/epoch (280 per class, std=0.0); minority images appear 1–2x/epoch; majority images appear 0–1x/epoch; cumulative 10-epoch exposure gap <= 1; identical seed reproduces identical sequence."],
            ["Environment", "Python unit test harness executing training/sampler.py against backend/dataset_processed/train/."],
            ["Procedure", "Iterate epochs 0–9 -> inspect per-class counts, per-image frequencies, and seed reproducibility -> assert all invariants hold."],
            ["Inter-Case Dependency", "None."],
        ]),
        ("Table 7.20: Test Case PG-TC-010 — Cross-Viewport Browser UI & Workflow Verification", [
            ["Identifier", "PG-TC-010"],
            ["Feature Under Test", "Responsive SPA layout, 5-stage workflow simulator, drag-drop preview, and live result rendering"],
            ["Input", "Live Flask server loaded in Chrome across desktop (1366x768) and mobile viewport breakpoints; upload Yellow (Sugarcane)_11.jpg."],
            ["Expected Output", "Zero console errors, crisp local FileReader preview, smooth loading indicator, live diagnosis card displaying Sugarcane / Yellow / Infected / 98.6% / Top-3 / Treatment, and clean reset via Perform New Scan."],
            ["Environment", "Local Flask server + Chrome DevTools automated verification."],
            ["Procedure", "Navigate /, /howitworks, /workspace, /contact -> upload test leaf -> verify DOM rendering and capture screenshots (Figures 6.2–6.6)."],
            ["Inter-Case Dependency", "PG-TC-001, PG-TC-004."],
        ]),
    ]
    for cap, rows in test_cases:
        add_styled_table(doc, ["Field", "Specification"], rows, col_widths=[1.65, 4.90], caption=cap)

    # ------------------------------------------------------------------
    # 7.5 TEST PROCEDURE SPECIFICATION
    # ------------------------------------------------------------------
    add_h2(doc, "7.5 Test Procedure Specification")
    add_h3(doc, "7.5.1 Identifier")
    add_para(doc, "PG-TPS-001 — References Test Design Specification PG-TDS-001.")
    add_h3(doc, "7.5.2 Purpose")
    add_para(
        doc,
        "Defines the exact step-by-step operational sequence required to verify checkpoint integrity, execute unit "
        "and API suites, evaluate the untouched 3,619-image test dataset, and log regression fixes."
    )
    add_h3(doc, "7.5.3 Special Requirements")
    add_bullets(doc, [
        "Verify SHA-256 of backend/models/plantguard_efficientnet.pth (0fe527...8d00) and class_names.json (e565fa...cc1) before testing.",
        "Run verification scripts with python -B so read-only checks do not alter project directories.",
        "Keep backend/dataset_processed/test/ strictly untouched during training; evaluate it only after Epoch 8 selection.",
    ])
    add_h3(doc, "7.5.4 Procedure Steps")
    add_bullets(doc, [
        ("Set Up: ", "Confirm Python 3.10+, PyTorch, Torchvision, Flask, and Pillow are installed; launch server via python backend/run.py or attach Flask test harness."),
        ("Start: ", "Verify GET / loads home.html cleanly and GET /api/stats returns HTTP 200 JSON."),
        ("Proceed: ", "Execute PG-TC-001 through PG-TC-010 sequentially, inspecting parsed crop/disease strings, top-3 probabilities, HTTP status codes, sampler fairness, and UI toast feedback."),
        ("Measure: ", "Record test accuracy (96.96%), Macro F1 (0.9696), Test Loss (0.5525), per-class F1 across all 71 classes, and single-image inference latency."),
        ("Stop & Wrap Up: ", "Record all outcomes in Test Log PG-TL-001, log any anomaly in PG-TIR-*, confirm all fixes via retesting, and finalize PG-TSR-001."),
        ("Contingencies: ", "If any checkpoint load fails or falls back to MD5, halt testing immediately, inspect file checksums, and resolve before re-running."),
    ])

    # ------------------------------------------------------------------
    # 7.6 TEST ITEM TRANSMITTAL REPORT
    # ------------------------------------------------------------------
    add_h2(doc, "7.6 Test Item Transmittal Report")
    add_h3(doc, "7.6.1 Identifier")
    add_para(doc, "PG-TITR-001")
    add_h3(doc, "7.6.2 Transmitted Items")
    add_styled_table(
        doc,
        ["#", "Transmitted Item", "Version", "Responsible", "Reference"],
        [
            ["1", "PlantGuard AI Flask Backend & SPA Frontend", "1.0", MEMBERS_STR, "PG-TP-001"],
            ["2", "Fine-Tuned Epoch 8 Model (plantguard_efficientnet.pth)", "Epoch 8", MEMBERS_STR, "PG-TDS-001"],
            ["3", "71-Class Taxonomy (class_names.json)", "1.0", MEMBERS_STR, "PG-TDS-001"],
            ["4", "Cleaned Untouched Test Split (3,619 Images)", "Phase 6", MEMBERS_STR, "PG-TDS-001"],
            ["5", "Sampler & Colab Training Scripts (training/)", "1.0", MEMBERS_STR, "PG-TP-001"],
        ],
        col_widths=[0.40, 2.50, 0.85, 1.75, 1.05],
        caption="Table 7.21: Test Item Transmittal Register (PG-TITR-001)",
        center_cols=[0, 2, 4],
    )
    add_h3(doc, "7.6.3 Location")
    add_para(
        doc,
        "All transmitted release items reside in the structured project workspace under backend/, frontend/, "
        "backend/models/, backend/dataset_processed/, training/, and baseline_backup/ (read-only preservation)."
    )
    add_h3(doc, "7.6.4 Status")
    add_para(
        doc,
        "All transmitted items represent Release Candidate 1.0 of PlantGuard AI. Both defects discovered during "
        "integration testing (PG-TIR-001 and PG-TIR-002) have been permanently resolved and verified via retest. "
        "Formal project sign-off is consolidated at Section 7.9.8."
    )

    # ------------------------------------------------------------------
    # 7.7 TEST LOG (Recording Actual Smoke Tests + Real Defects Fixed)
    # ------------------------------------------------------------------
    add_h2(doc, "7.7 Test Log")
    add_h3(doc, "7.7.1 Identifier & 7.7.2 Description")
    add_para(
        doc,
        "PG-TL-001 records chronological execution results from Colab GPU evaluation (3,619 untouched test images), "
        "read-only local checkpoint verification, backend integration testing, incident remediation, and final "
        "4-sample smoke validation."
    )
    add_h3(doc, "7.7.3 Activity and Event Entries")
    log_rows = [
        ["PG-TL-001", "Dec 2026 (Colab)", "Colab Test Eval (PG-TC-006)", "PASS", "Epoch 8 on 3,619 test imgs: Loss 0.5525 | Acc 96.96% | Macro F1 0.9696 | 33/71 classes at 1.0000 F1."],
        ["PG-TL-002", "Dec 23, 2026", "Checkpoint Audit (PG-TC-001)", "PASS", "plantguard_efficientnet.pth (16,700,341 B, SHA-256 0fe527...8d00) loaded strict=True (360/360 keys); backup intact."],
        ["PG-TL-003", "Dec 23, 2026", "Parity Check (PG-TC-004)", "FAIL", "backend/model_engine.py still used Resize(256)+CenterCrop(224) & omitted EXIF transpose vs. Colab Resize((224,224)). Logged PG-TIR-001."],
        ["PG-TL-004", "Dec 23, 2026", "Label Parser Check (PG-TC-003)", "FAIL", "rfind('(') split 'Northern Leaf Blight (Corn (maize))' into crop='maize)' and Cherry into 'including sour)'. Logged PG-TIR-002."],
        ["PG-TL-005", "Dec 23, 2026", "Retest PG-TC-004 (After Fix)", "PASS", "Applied ImageOps.exif_transpose() + Resize((224,224)); Yellow (Sugarcane) confidence aligned at 98.6% (exact parity)."],
        ["PG-TL-006", "Dec 23, 2026", "Retest PG-TC-003 (All 71 Labels)", "PASS", "Balanced right-to-left paren scan verified 71/71 labels with 0 unbalanced strings (Corn (maize), Cherry (including sour), Orange, Grape)."],
        ["PG-TL-007", "Dec 23, 2026", "4-Sample Smoke Test (PG-TC-001)", "PASS", "4/4 correct via analyze_leaf(): Yellow (Sugarcane) 98.6%, Northern Leaf Blight (Corn (maize)) 98.6%, Powdery mildew (Cherry (including sour)) 96.8%, Algal Leaf Spot (Jackfruit) 98.2%."],
        ["PG-TL-008", "Dec 23, 2026", "Negative & Corrupt Upload (PG-TC-002)", "PASS", "Unsupported extensions and undecodable files trapped cleanly with HTTP 400 JSON; zero crashes."],
        ["PG-TL-009", "Dec 23, 2026", "Unknown Disease Check (PG-TC-005)", "PASS", "Index 57 ('Unknown Disease') parsed cleanly to crop='Unknown', disease='Unknown Disease', status='Infected'."],
        ["PG-TL-010", "Dec 23, 2026", "API Telemetry & Contact (PG-TC-007/008)", "PASS", "/api/stats, /api/history, DELETE, and /api/contact verified returning expected JSON structures."],
        ["PG-TL-011", "Dec 23, 2026", "Sampler 10-Epoch Dry-Run (PG-TC-009)", "PASS", "Exact 19,880 samples/epoch (280/class), max repeat 2, cumulative exposure gap <=1, seed 42 deterministic."],
        ["PG-TL-012", "Dec 23, 2026", "Live Browser UI Walkthrough (PG-TC-010)", "PASS", "All 6 screens verified live on Flask + Epoch 8 model; screenshots captured (Figures 6.2–6.6)."],
    ]
    log_hl = {2: HEX_CRIT_ROW, 3: HEX_CRIT_ROW}
    add_styled_table(
        doc,
        ["Entry ID", "Date", "Procedure / Case", "Result", "Observed Evidence & Notes"],
        log_rows,
        col_widths=[0.80, 0.90, 1.45, 0.55, 2.85],
        caption="Table 7.22: Execution Test Log (PG-TL-001) — Actual Verified Runs",
        highlight_rows=log_hl,
        center_cols=[0, 3],
    )

    add_h3(doc, "7.7.4 Supporting Automated Unit & Live Smoke Evidence")
    add_para(
        doc,
        "Tables 7.23 through 7.25 document the granular automated verification outputs backing Test Log entries "
        "PG-TL-001 through PG-TL-012, covering ClassBalancedEpochSampler 10-epoch fairness, nested-parenthesis "
        "taxonomy parsing, and live multi-crop inference smoke tests."
    )
    add_styled_table(
        doc,
        ["Representative Class (Bucket)", "Original Train N", "Samples / Epoch", "Max Repeat / Epoch", "10-Epoch Exposure Gap", "Status"],
        [
            ["Yellow (Sugarcane) — Minority", "187", "280", "2 (100% seen >=1x)", "<= 1 (14–15 total)", "PASS"],
            ["Aphids (Cotton) — Minority", "224", "280", "2 (100% seen >=1x)", "<= 1 (12–13 total)", "PASS"],
            ["Bacterial spot (Tomato) — Exact", "280", "280", "1 (All distinct)", "0 (10 total each)", "PASS"],
            ["Unknown Disease — Majority", "346", "280", "1 (All distinct)", "<= 1 (8–9 total)", "PASS"],
            ["**ALL 71 CLASSES (Total/Epoch)**", "**19,248**", "**19,880**", "**<= 2**", "**<= 1 Across All 71**", "**PASS**"],
        ],
        col_widths=[1.85, 0.85, 0.95, 1.15, 1.15, 0.60],
        caption="Table 7.23: ClassBalancedEpochSampler 10-Epoch Deterministic Dry-Run Verification",
        center_cols=[1, 2, 3, 4, 5],
    )
    add_styled_table(
        doc,
        ["Raw Taxonomy Label (class_names.json)", "Parsed Crop", "Parsed Disease", "Status", "Balanced"],
        [
            ["Cercospora leaf spot Gray leaf spot (Corn (maize))", "Corn (maize)", "Cercospora leaf spot Gray leaf spot", "Infected", "PASS"],
            ["Common rust (Corn (maize))", "Corn (maize)", "Common rust", "Infected", "PASS"],
            ["Northern Leaf Blight (Corn (maize))", "Corn (maize)", "Northern Leaf Blight", "Infected", "PASS"],
            ["healthy (Corn (maize))", "Corn (maize)", "healthy", "Healthy", "PASS"],
            ["Powdery mildew (Cherry (including sour))", "Cherry (including sour)", "Powdery mildew", "Infected", "PASS"],
            ["healthy (Cherry (including sour))", "Cherry (including sour)", "healthy", "Healthy", "PASS"],
            ["Haunglongbing (Citrus greening) (Orange)", "Orange", "Haunglongbing (Citrus greening)", "Infected", "PASS"],
            ["Esca (Black Measles) (Grape)", "Grape", "Esca (Black Measles)", "Infected", "PASS"],
            ["Leaf blight (Isariopsis Leaf Spot) (Grape)", "Grape", "Leaf blight (Isariopsis Leaf Spot)", "Infected", "PASS"],
            ["Unknown Disease", "Unknown", "Unknown Disease", "Infected", "PASS"],
        ],
        col_widths=[2.25, 1.25, 1.75, 0.65, 0.65],
        caption="Table 7.24: Post-Fix Nested-Parenthesis & Edge-Case Label Parsing Verification (71/71 Passed)",
        center_cols=[3, 4],
    )
    add_styled_table(
        doc,
        ["Test Sample (backend/dataset_processed/test/)", "Parsed Crop", "Parsed Disease", "Status", "Confidence", "Outcome"],
        [
            ["Yellow (Sugarcane)_11.jpg (243x512)", "Sugarcane", "Yellow", "Infected", "98.6%", "PASS"],
            ["Northern Leaf Blight (Corn (maize)) sample", "Corn (maize)", "Northern Leaf Blight", "Infected", "98.6%", "PASS"],
            ["Powdery mildew (Cherry (including sour)) sample", "Cherry (including sour)", "Powdery mildew", "Infected", "96.8%", "PASS"],
            ["Algal Leaf Spot (Jackfruit)_14.jpg (256x256)", "Jackfruit", "Algal Leaf Spot", "Infected", "98.2%", "PASS"],
        ],
        col_widths=[2.05, 1.25, 1.25, 0.65, 0.72, 0.63],
        caption="Table 7.25: Live End-to-End Inference Smoke Test Verification (PlantDiseaseEngine.analyze_leaf)",
        center_cols=[3, 4, 5],
    )

    add_h3(doc, "7.7.5 Independent Test-Set Generalization & Error-Cluster Analysis")
    add_para(
        doc,
        "Evaluating the deployed Epoch 8 checkpoint across all 3,619 untouched test images demonstrated strong, "
        "uniform generalization across the 71-class taxonomy: 33 of 71 classes (46.5%) achieved a perfect 1.0000 "
        "F1 score, and overall test accuracy (96.96%) and Macro F1 (0.9696) matched Epoch 8 validation accuracy "
        "(96.94%) and Macro F1 (0.9710) within 0.14 percentage points—confirming the absence of validation overfitting."
    )
    add_para(
        doc,
        "Qualitative review of the ten weakest test classes (Table 2.16) confirms that residual errors concentrate "
        "almost exclusively within same-species foliar comparisons rather than cross-crop confusions: specifically "
        "Pumpkin diseases (Bacterial Leaf Spot F1 0.7573, Powdery Mildew 0.8571, Healthy Leaf 0.8593, Downy Mildew "
        "0.9134), Rice pathologies (Healthy 0.7586, Hispa 0.7692, LeafBlast 0.8660), and subtle Sugarcane discoloration "
        "(Healthy 0.9167, Mosaic 0.9167). Because early fungal lesions, insect feeding streaks, and nutrient yellowing "
        "share overlapping visual textures under varying sunlight, surfacing the ranked Top-3 softmax predictions in "
        "the web interface directly mitigates single-label over-reliance during field inspection."
    )

    # ------------------------------------------------------------------
    # 7.8 TEST INCIDENT REPORTS (Real Defects Found & Resolved!)
    # ------------------------------------------------------------------
    add_h2(doc, "7.8 Test Incident Report")
    add_para(
        doc,
        "During pre-release verification on December 23, 2026, two genuine defects in backend/model_engine.py were "
        "discovered, logged under IEEE 829 incident identifiers PG-TIR-001 and PG-TIR-002, fixed via minimal "
        "isolated edits, and closed after complete regression verification."
    )

    add_h3(doc, "7.8.1 Incident PG-TIR-001 — Inference Preprocessing & EXIF Mismatch")
    add_styled_table(
        doc,
        ["Field", "Incident Record (PG-TIR-001)"],
        [
            ["Identifier & Log Ref", "PG-TIR-001 (Logged in PG-TL-003; Retest PASS in PG-TL-005)"],
            ["Summary", "backend/model_engine.py applied Resize(256) -> CenterCrop(224) without EXIF orientation correction, diverging from the Colab Epoch 8 training/eval transform Resize((224, 224))."],
            ["Actual vs. Expected", "Non-square portrait leaf photos (e.g., 243x512 Sugarcane leaf) had ~56% of top/bottom foliage cropped out (confidence 97.91% vs. 98.55% under direct Resize((224,224))); EXIF-rotated phone photos risked sideways inference."],
            ["Root Cause", "model_engine.py retained the legacy baseline transform from old backend/train_model.py after swapping in the new Colab fine-tuned checkpoint."],
            ["Resolution & Verification", "Imported PIL.ImageOps, applied ImageOps.exif_transpose(img).convert('RGB') inside a safe context manager, and updated transform to Resize((224, 224)). Regression test PG-TL-005 confirmed exact parity (98.6% on Yellow (Sugarcane))."],
            ["Impact & Status", "Severity: High (Training-Serving Skew) -> Status: CLOSED / RESOLVED."],
        ],
        col_widths=[1.65, 4.90],
        caption="Table 7.26: Test Incident Report PG-TIR-001 (Preprocessing Alignment Defect)",
    )

    add_h3(doc, "7.8.2 Incident PG-TIR-002 — Nested-Parenthesis Class-Name Truncation")
    add_styled_table(
        doc,
        ["Field", "Incident Record (PG-TIR-002)"],
        [
            ["Identifier & Log Ref", "PG-TIR-002 (Logged in PG-TL-004; Retest PASS in PG-TL-006)"],
            ["Summary", "PlantDiseaseEngine._parse_class_name() used plain str.rfind('('), breaking crop and disease names for taxonomy classes containing nested parentheses."],
            ["Actual vs. Expected", "Actual: 'Northern Leaf Blight (Corn (maize))' parsed to crop='maize)', disease='Northern Leaf Blight (Corn'; 'Powdery mildew (Cherry (including sour))' parsed to crop='including sour)'. Expected: crop='Corn (maize)' / crop='Cherry (including sour)'."],
            ["Root Cause", "rfind('(') matched the innermost opening parenthesis instead of the balanced opening parenthesis pairing with the trailing ')'."],
            ["Resolution & Verification", "Replaced rfind('(') with a right-to-left parenthesis-depth counter. Exhaustive unit test PG-TL-006 confirmed 0 unbalanced parses across all 71/71 labels in class_names.json, and live smoke test PG-TL-007 confirmed clean display on Corn (maize) and Cherry (including sour)."],
            ["Impact & Status", "Severity: Medium (UI Output Accuracy) -> Status: CLOSED / RESOLVED."],
        ],
        col_widths=[1.65, 4.90],
        caption="Table 7.27: Test Incident Report PG-TIR-002 (Nested-Parenthesis Label Parser Defect)",
    )

    # ------------------------------------------------------------------
    # 7.9 TEST SUMMARY REPORT
    # ------------------------------------------------------------------
    add_h2(doc, "7.9 Test Summary Report")
    add_h3(doc, "7.9.1 Identifier & 7.9.2 Summary")
    add_para(
        doc,
        "PG-TSR-001 summarizes all testing activities performed across PlantGuard AI Version 1.0, confirming that "
        "both the fine-tuned EfficientNet-B0 classifier and the aligned Flask web application satisfy every project "
        "acceptance threshold."
    )
    add_styled_table(
        doc,
        ["Testing Metric", "Verified Result", "Notes"],
        [
            ["Formal Test Cases Defined", "10 (PG-TC-001 – PG-TC-010)", "Covers 100% of REQ-01–16, NFR-01–10, sampler & live UI"],
            ["Total Log Entries Executed", "12 (PG-TL-001 – PG-TL-012)", "Includes initial detections, post-fix retests, sampler & UI"],
            ["Incidents Raised / Resolved / Open", "2 / 2 / 0", "PG-TIR-001 (preprocessing) & PG-TIR-002 (label parser) closed"],
            ["71-Label Parser Verification", "71 / 71 PASS (0 unbalanced)", "Exhaustive check across backend/models/class_names.json"],
            ["Live Engine Smoke Test", "4 / 4 PASS (100%)", "Sugarcane 98.6%, Corn 98.6%, Cherry 96.8%, Jackfruit 98.2%"],
            ["Independent Test Accuracy (3,619 imgs)", "96.96%", "Exceeds 90.0% target by +6.96 percentage points"],
            ["Independent Test Macro F1 (3,619 imgs)", "0.9696 (96.96%)", "33 / 71 classes achieved perfect F1 = 1.0000"],
            ["Independent Test Loss (LS=0.05)", "0.5525", "Closely matches Epoch 8 Val Loss (0.5499) — zero overfitting"],
        ],
        col_widths=[2.25, 1.55, 2.75],
        caption="Table 7.28: Final Test Summary Metrics (PG-TSR-001)",
        center_cols=[1],
    )

    add_h3(doc, "7.9.3 Variances")
    add_para(
        doc,
        "Two minor schedule variances occurred during Week 28–29 while diagnosing and remediating PG-TIR-001 and "
        "PG-TIR-002; both were absorbed inside the planned two-day remediation window without delaying final delivery."
    )
    add_h3(doc, "7.9.4 Comprehensiveness Assessment")
    add_para(
        doc,
        "Testing comprehensively validated every software and ML layer: cryptographic SHA-256 verification of model "
        "files, 10-epoch dry-run fairness verification of ClassBalancedEpochSampler, exhaustive 71-label taxonomy "
        "testing, preprocessing parity checks, negative/corrupt upload rejection, and full-scale 3,619-image "
        "independent test evaluation."
    )
    add_h3(doc, "7.9.5 Summary of Results & Honest Evaluation of Limitations")
    add_para(
        doc,
        "PlantGuard AI Version 1.0 is verified ready for academic submission and supervised field demonstration. "
        "In keeping with rigorous engineering transparency, four known scope boundaries and residual limitations are "
        "explicitly documented:"
    )
    add_bullets(doc, [
        ("Inactive MD5 Fallback Code: ", "backend/model_engine.py retains a legacy MD5 fallback branch intended strictly for lightweight serverless environments lacking PyTorch. It is verified INACTIVE locally (TORCH_AVAILABLE=True, _model=EfficientNet), but deployments must always verify PyTorch availability."),
        ("Closed-Set Unknown Disease Handling: ", "Class index 57 ('Unknown Disease') is predicted directly via softmax argmax with no secondary confidence-cutoff rejection threshold; it reports status='Infected' as a precautionary alert rather than declaring a leaf healthy."),
        ("Historical Base-Weight Overlap Caveat: ", "Fine-tuning initialized from the August 2026 base checkpoint trained on the pre-Phase-5 dataset before re-splitting; therefore, partial feature-level familiarity with some cleaned validation/test leaves cannot be mathematically excluded, even though the Epoch 8 fine-tuning split itself has zero cross-split source-family leakage."),
        ("Intra-Crop Pumpkin & Rice Confusion: ", "The lowest test F1 scores cluster in visually subtle Pumpkin and Rice categories (Bacterial Leaf Spot (Pumpkin) 0.7573, Healthy (Rice) 0.7586, Hispa (Rice) 0.7692), motivating Top-3 probability display and future field-photo enrichment."),
    ])

    add_h3(doc, "7.9.6 Summary of Testing Activities")
    add_styled_table(
        doc,
        ["Testing Activity", "Staff Days", "Machine / GPU Time", "Elapsed Days"],
        [
            ["Test Split & Checksum Verification", "2 days", "2 hours (CPU)", "2 days"],
            ["Colab 3,619-Image Epoch 8 Test Eval", "1 day", "15 minutes (Tesla T4)", "1 day"],
            ["Unit Testing (Sampler, EXIF, 71-Label Parser)", "3 days", "4 hours (CPU)", "3 days"],
            ["Flask API & UI System Testing", "4 days", "6 hours (CPU)", "4 days"],
            ["Incident Remediation (PG-TIR-001/002) & Retest", "2 days", "3 hours (CPU)", "2 days"],
            ["Acceptance Testing & PG-TSR-001 Reporting", "2 days", "2 hours (CPU)", "2 days"],
            ["**TOTAL**", "**14 days**", "**~17.25 hours**", "**14 days**"],
        ],
        col_widths=[2.60, 1.15, 1.55, 1.25],
        caption="Table 7.29: Summary of Testing Effort and Machine Time",
        center_cols=[1, 2, 3],
    )

    add_h3(doc, "7.9.7 Conclusion & Future Enhancements")
    add_para(
        doc,
        "PlantGuard AI successfully achieved every academic, machine learning, and software engineering milestone "
        "defined at project inception. Starting from an uncleaned 28,315-image repository and a frozen-backbone "
        "baseline model (86.04% original validation accuracy; 90.43% on cleaned validation data), systematic "
        "six-phase data hygiene, deterministic class-balanced sampling (K = 280), and full-network EfficientNet-B0 "
        "fine-tuning elevated independent test performance to 96.96% accuracy and 0.9696 Macro F1 across 71 classes "
        "(with 33 classes attaining 100% test F1). Integrating the verified Epoch 8 checkpoint into a clean, "
        "EXIF-aligned Flask web platform provides farmers, students, and extension officers with sub-second, "
        "registration-free foliar disease screening."
    )
    add_bullets(doc, [
        ("Expanded Field Photography for Pumpkin & Rice: ", "Collect diverse natural-lighting field images of Bacterial Leaf Spot (Pumpkin), Healthy (Rice), and Hispa (Rice) to lift the weakest intra-crop classes above 90% F1."),
        ("Calibrated Out-of-Distribution Rejection: ", "Add a temperature-scaled entropy or maximum-softmax confidence threshold on top of class index 57 to flag non-leaf photographs even more reliably."),
        ("Regional Multi-Language Agronomic Guidance: ", "Localize diagnostic labels and treatment cards into Urdu and Punjabi alongside English to maximize adoption among Sargodha and Punjab growers."),
        ("Optional Persistent Cloud & Edge Deployment: ", "Connect the conceptual relational schema (Section 5.2) for multi-season farm history tracking and export quantized ONNX weights for offline rural screening."),
    ])

    add_h3(doc, "7.9.8 Final Approvals")
    add_para(
        doc,
        "The undersigned project team members and supervisor confirm that PlantGuard AI Version 1.0 documentation, "
        "dataset verification records, fine-tuned model evaluation metrics, and IEEE Std 829 test artifacts have "
        "been reviewed and approved for Final Year Project submission."
    )
    add_styled_table(
        doc,
        ["Name", "Title / Role", "Signature / Date"],
        [
            ["Huma Mumtaz", "FYP Project Member", ""],
            ["Mahnoor Nadeem", "FYP Project Member", ""],
            ["Sahil Azhar", "FYP Project Member", ""],
            [SUPERVISOR_STR, "Project Manager / FYP Supervisor", ""],
        ],
        col_widths=[2.45, 2.25, 1.85],
        caption="Table 7.30: Final Project & Test Summary Approvals",
    )

