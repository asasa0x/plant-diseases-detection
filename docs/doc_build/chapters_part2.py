"""
PlantGuard AI FYP Documentation — Part 2:
  - Chapter 4: Third Deliverable — Object-Oriented Design (4.1 – 4.9)
  - Chapter 5: Second & Third Deliverable — Structured Approach (5.1 – 5.6)
  - Chapter 6: Fourth Deliverable — User Interface Design (6.1 – 6.5)
"""

import os
from doc_helpers import (
    HEX_PRIMARY, HEX_SECONDARY, HEX_WARN_BG,
    add_chapter, add_h2, add_h3, add_para, add_bullets,
    add_styled_table, add_figure, add_callout,
)


# ==============================================================================
# CHAPTER 4: THIRD DELIVERABLE — OBJECT-ORIENTED DESIGN
# ==============================================================================
def build_chapter_4(doc, diag_dir):
    add_chapter(doc, "Chapter 4: Third Deliverable — Object-Oriented Design")

    add_h2(doc, "4.1 Introduction")
    add_para(
        doc,
        "Object-oriented design transforms the verified requirements of Chapter 3 into modular software abstractions, "
        "interaction timelines, formal operation contracts, class hierarchies, state machines, and storage schemas. "
        "Every artifact in this chapter reflects the exact implemented architecture of PlantGuard AI—comprising the "
        "browser client (frontend/static/js/script.js), Flask REST controller (backend/app.py), and PyTorch inference "
        "engine (backend/model_engine.py)."
    )

    add_h2(doc, "4.2 Domain Model")
    add_para(
        doc,
        "The conceptual Domain Model (Figure 4.1) captures core agricultural diagnosis entities and their structural "
        "associations independently of low-level syntax. A UserSession submits one or more LeafImageInput files "
        "through the browser workspace. Each image passes through the PreprocessingStage (EXIF transpose, RGB "
        "conversion, 224x224 resize, and ImageNet normalization) before entering PlantDiseaseClassifier "
        "(EfficientNet-B0), which references the 71-label ClassTaxonomy to generate a DiseasePrediction, a "
        "TopKRanking (top-3 probabilities), a TreatmentAdvisory, and an optional in-memory ScanHistoryRecord."
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_4_1_domain_model.png"),
        "Figure 4.1: Object-Oriented Domain Model — PlantGuard AI",
        width_inches=6.4,
    )

    add_h3(doc, "4.2.1 Domain Entity Summary")
    add_styled_table(
        doc,
        ["Domain Entity", "Conceptual Responsibility"],
        [
            ["UserSession", "Represents a browser session interacting with PlantGuard AI pages, telemetry counters, and uploads."],
            ["LeafImageInput", "Uploaded plant leaf photograph (JPG, JPEG, PNG, WEBP, BMP <= 16 MB) including raw EXIF metadata."],
            ["PreprocessingStage", "Standardizes EXIF orientation, RGB channels, 224x224 geometry, and ImageNet tensor statistics."],
            ["ClassTaxonomy", "Immutable 71-entry mapping (backend/models/class_names.json) spanning 20 crops + Unknown Disease (index 57)."],
            ["PlantDiseaseClassifier", "Fine-tuned EfficientNet-B0 neural network (4,098,499 parameters, 360 state-dict keys) executing CPU/CUDA inference."],
            ["DiseasePrediction", "Primary classification outcome holding parsed crop, disease name, Healthy/Infected status, and confidence %."],
            ["TopKRanking", "Top-3 softmax probability entries ranked descending to communicate diagnostic ambiguity transparently."],
            ["TreatmentAdvisory", "Status-aware agricultural guidance providing preventive care for healthy leaves or targeted intervention for infections."],
            ["ScanHistoryRecord", "In-memory server record (id, filename, image_path, diagnosis fields, timestamp) created after each scan."],
            ["ContactInquiry", "Structured sender inquiry (name, email, message) dispatched via POST /api/contact and SMTP."],
        ],
        col_widths=[1.75, 4.80],
        caption="Table 4.1: PlantGuard AI Domain Entity Summary",
        font_size=8.8,
    )

    add_h2(doc, "4.3 System Sequence Diagrams (SSD)")
    add_para(
        doc,
        "System Sequence Diagrams treat PlantGuard AI as a unified black box to clarify external events initiated by "
        "users and responses returned across the system boundary."
    )
    add_h3(doc, "4.3.1 SSD: Multi-Crop Leaf Disease Diagnosis")
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_4_2_ssd_diagnosis.png"),
        "Figure 4.2: System Sequence Diagram (SSD) — Multi-Crop Leaf Disease Diagnosis",
        width_inches=6.3,
    )

    add_h3(doc, "4.3.2 SSD: Session Telemetry, History & Contact Dispatch")
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_4_3_ssd_history_contact.png"),
        "Figure 4.3: System Sequence Diagram (SSD) — Session Telemetry, History & Contact Dispatch",
        width_inches=6.3,
    )

    add_h2(doc, "4.4 Sequence Diagrams")
    add_para(
        doc,
        "Detailed UML Sequence Diagrams open the system black box to show exact method invocations across browser "
        "JavaScript, Flask route handlers, PlantDiseaseEngine, and PyTorch EfficientNet-B0."
    )
    add_h3(doc, "4.4.1 Sequence Diagram: End-to-End POST /api/predict Inference Pipeline")
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_4_4_seq_inference.png"),
        "Figure 4.4: UML Sequence Diagram — End-to-End Leaf Diagnosis Pipeline (POST /api/predict)",
        width_inches=6.45,
    )

    add_h3(doc, "4.4.2 Sequence Diagram: Invalid Upload Rejection & Unknown Disease Handling")
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_4_5_seq_error_unknown.png"),
        "Figure 4.5: UML Sequence Diagram — Invalid File Rejection & Closed-Set Unknown Disease Flow",
        width_inches=6.3,
    )

    add_h2(doc, "4.5 Collaboration Diagram")
    add_para(
        doc,
        "Figure 4.6 models object-to-object communication within the diagnostic subsystem, using numbered messages "
        "(1 through 9) to emphasize structural linkages among WorkspaceUI, FlaskController, PlantDiseaseEngine, "
        "PreprocessUnit, ClassTaxonomy, and ScanHistoryStore."
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_4_6_collaboration.png"),
        "Figure 4.6: UML Collaboration Diagram — PlantGuard AI Diagnostic Subsystem",
        width_inches=6.35,
    )

    add_h2(doc, "4.6 Operation Contracts")
    add_para(
        doc,
        "Operation contracts formalize preconditions, postconditions, and exception behavior for the four primary "
        "system operations derived from the sequence diagrams."
    )

    contracts = [
        ("Table 4.2: Operation Contract 1 — predict() [POST /api/predict]", [
            ["Name", "predict() — HTTP POST /api/predict (multipart/form-data)"],
            ["Responsibilities", "Validate uploaded leaf file format and size (<= 16 MB), sanitize filename, store image in UPLOAD_FOLDER, invoke PlantDiseaseEngine.analyze_leaf(), log scan record in memory, and return JSON payload."],
            ["Cross References", "UC-01, UC-02, UC-03, UC-04, UC-06, UC-07; Sequence Figure 4.4"],
            ["Preconditions", "Flask server is running; client submits multipart request with field 'file', 'fileInput', or 'image'."],
            ["Postconditions", "Validated image is written with timestamped secure filename; scan_history[0] records new ScanHistoryRecord; next_id increments by 1; HTTP 200 JSON returns {success: true, data, image_path}."],
            ["Exceptions", "Missing file (HTTP 400); unsupported extension/MIME (HTTP 400); payload > 16 MB (HTTP 413); decode failure (HTTP 400); unexpected runtime failure (HTTP 500)."],
        ]),
        ("Table 4.3: Operation Contract 2 — preprocess_image(image_path)", [
            ["Name", "PlantDiseaseEngine.preprocess_image(image_path: str)"],
            ["Responsibilities", "Decode image safely with PIL context manager, normalize smartphone EXIF rotation via ImageOps.exif_transpose(), convert to 3-channel RGB, resize to (224, 224), and apply ImageNet normalization."],
            ["Cross References", "UC-02, REQ-05, REQ-06; Sequence Figure 4.4"],
            ["Preconditions", "image_path points to an existing readable image file; PyTorch and Torchvision are loaded."],
            ["Postconditions", "Returns float32 tensor of shape (1, 3, 224, 224) placed on _device (CPU/CUDA), matching Colab fine-tuning preprocessing identically."],
            ["Exceptions", "Raises ValueError('Unable to decode image file: ...') on truncated, zero-byte, or non-image binary files."],
        ]),
        ("Table 4.4: Operation Contract 3 — analyze_leaf(image_path)", [
            ["Name", "PlantDiseaseEngine.analyze_leaf(image_path: str) -> dict"],
            ["Responsibilities", "Ensure singleton EfficientNet-B0 model is loaded (strict=True, weights_only=True), run forward inference under torch.no_grad(), compute softmax top-3 rankings, parse balanced nested-parenthesis class names, and build treatment text."],
            ["Cross References", "UC-03, UC-04, UC-05, REQ-08..REQ-11; Sequence Figures 4.4 & 4.5"],
            ["Preconditions", "backend/models/plantguard_efficientnet.pth (360 keys) and class_names.json (71 labels) are readable."],
            ["Postconditions", "Returns dictionary {crop, disease, status, confidence, treatment, top_predictions[3]} with balanced crop/disease names and rounded percentage confidences."],
            ["Exceptions", "Propagates ValueError on corrupt image; falls back to inactive-locally MD5 branch only if TORCH_AVAILABLE is False or checkpoint loading fails."],
        ]),
        ("Table 4.5: Operation Contract 4 — handle_contact() [POST /api/contact]", [
            ["Name", "handle_contact() — HTTP POST /api/contact (JSON or Form)"],
            ["Responsibilities", "Validate non-empty sender name, email, and message fields and forward a formatted HTML + plain-text notification to configured FEEDBACK_RECIPIENT_EMAILS via Python smtplib."],
            ["Cross References", "UC-09, REQ-16; SSD Figure 4.3"],
            ["Preconditions", "User submits contact form containing name, email, and message."],
            ["Postconditions", "If SMTP_USERNAME and SMTP_PASSWORD are set, TLS SMTP email is dispatched; otherwise a structured development simulation log is printed; HTTP 200 JSON returns {success: true, message}."],
            ["Exceptions", "Missing required field (HTTP 400); SMTP authentication/network timeout failure (HTTP 500)."],
        ]),
        ("Table 4.6: Operation Contract 5 — _parse_class_name(class_name)", [
            ["Name", "PlantDiseaseEngine._parse_class_name(class_name: str) -> (crop, disease, status)"],
            ["Responsibilities", "Separate canonical 71-class taxonomy strings into clean crop species, disease name, and Healthy/Infected status without breaking nested parentheses."],
            ["Cross References", "UC-04, REQ-11, PG-TC-003, PG-TIR-002"],
            ["Preconditions", "class_name is a valid string element indexed from backend/models/class_names.json."],
            ["Postconditions", "Returns balanced (crop, disease, status) tuple across all 71/71 labels (e.g., Corn (maize), Cherry (including sour), Orange, Grape, and Unknown Disease)."],
            ["Exceptions", "Unrecognized format falls back cleanly to crop='Unknown', disease=class_name, status='Infected' without raising exceptions."],
        ]),
        ("Table 4.7: Operation Contract 6 — get_stats() & get_history() [GET /api/stats, /api/history]", [
            ["Name", "get_stats() & get_history() — HTTP GET /api/stats and /api/history"],
            ["Responsibilities", "Compute real-time healthy vs. infected scan counters and return chronological in-memory ScanRecord entries."],
            ["Cross References", "UC-07, REQ-14, PG-TC-007; SSD Figure 4.3"],
            ["Preconditions", "Flask WSGI server is active with in-memory scan_history initialized."],
            ["Postconditions", "Returns HTTP 200 JSON containing aggregate counters (total_scans, db_scans, healthy_scans, infected_scans) or ordered scan record array."],
            ["Exceptions", "Returns empty list (count=0) cleanly when no scans have been executed since server start."],
        ]),
    ]
    for cap, rows in contracts:
        add_styled_table(doc, ["Field", "Specification Detail"], rows, col_widths=[1.45, 5.10], caption=cap)

    add_h2(doc, "4.7 Design Class Diagram")
    add_para(
        doc,
        "PlantGuard AI follows a clean three-layer web architecture separating client presentation scripts, Flask/"
        "PyTorch domain services, and lightweight file-based / in-memory asset stores."
    )
    add_h3(doc, "4.7.1 Presentation Layer")
    add_para(
        doc,
        "Implemented in frontend/templates/*.html, frontend/static/css/style.css, and frontend/static/js/script.js. "
        "Logical client modules (WorkspaceUI, NavigationController, ContactAndStatsUI) manage drag-and-drop file "
        "validation, FileReader local previews, Fetch API requests, 5-stage workflow animation, and dynamic result DOM updates."
    )
    add_h3(doc, "4.7.2 Domain / Application Layer")
    add_para(
        doc,
        "Implemented in backend/app.py and backend/model_engine.py. FlaskAppController handles HTTP routing, upload "
        "validation, and session stats; PlantDiseaseEngine manages lazy model loading, EXIF-aware 224x224 tensor "
        "preprocessing, PyTorch inference, balanced label parsing, and treatment formatting; EmailDispatcher manages SMTP delivery."
    )
    add_h3(doc, "4.7.3 Data & Asset Layer")
    add_para(
        doc,
        "Comprises immutable read-only model assets (backend/models/plantguard_efficientnet.pth and class_names.json), "
        "temporary upload storage (frontend/static/uploads/ locally or OS temp directory on Vercel), and the "
        "in-memory scan_history list."
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_4_7_class_diagram.png"),
        "Figure 4.7: Three-Layer Design Class Diagram — PlantGuard AI",
        width_inches=6.5,
    )

    add_h3(doc, "4.7.4 Key Class & Module Summary")
    add_styled_table(
        doc,
        ["Class / Module", "Layer", "Primary Responsibility"],
        [
            ["WorkspaceUI (script.js)", "Presentation", "Manages drag-and-drop ingestion, 16 MB client check, FileReader preview, loading bar, and result cards."],
            ["NavigationController (script.js)", "Presentation", "Controls sticky navbar, mobile burger toggle, smooth hash scrolling, ScrollSpy, and 5-stage demo loop."],
            ["ContactAndStatsUI (script.js)", "Presentation", "Validates contact inputs, posts JSON to /api/contact, fetches /api/stats, and renders toast notifications."],
            ["FlaskAppController (app.py)", "Domain", "Exposes page routes and REST endpoints (/api/predict, /api/stats, /api/history, /api/contact) with CORS/no-cache headers."],
            ["PlantDiseaseEngine (model_engine.py)", "Domain", "Loads EfficientNet-B0 strictly, runs EXIF + Resize((224,224)) preprocessing, computes softmax top-3, and parses 71 labels."],
            ["EmailDispatcher (app.py)", "Domain", "Formats HTML/text inquiry notifications and sends via TLS SMTP or dev console simulation."],
            ["ModelCheckpointStore", "Data / Asset", "Provides read-only access to plantguard_efficientnet.pth (16,700,341 B) and class_names.json (1,883 B)."],
            ["InMemoryScanHistory & TempUploadStore", "Data / Asset", "Retains transient session scan records in server RAM and stores sanitized uploaded image files."],
        ],
        col_widths=[2.05, 1.05, 3.45],
        caption="Table 4.8: Key Architectural Class and Module Responsibilities",
    )

    add_h3(doc, "4.7.5 Diagnostic API JSON Payload Specification (POST /api/predict)")
    add_para(
        doc,
        "Clear interface contracts between the presentation and domain layers prevent front-to-back integration drift. "
        "Table 4.9 specifies the exact JSON response schema returned by Flask POST /api/predict upon successful "
        "classification, directly mirroring backend/app.py and backend/model_engine.py."
    )
    add_styled_table(
        doc,
        ["JSON Field Path", "Data Type", "Example Value (Verified Live Run)", "Contract Description"],
        [
            ["success", "boolean", "true", "Indicates successful file ingestion, preprocessing, and neural classification."],
            ["image_path", "string", "/static/uploads/20261223_..._Yellow.jpg", "Sanitized relative URL pointing to the saved upload for UI display."],
            ["data.crop", "string", "Sugarcane", "Balanced-parenthesis parsed crop species name (or 'Unknown' for index 57)."],
            ["data.disease", "string", "Yellow", "Parsed foliar condition name (e.g., Yellow, Northern Leaf Blight, Healthy)."],
            ["data.status", "string", "Infected", "Normalized binary health badge ('Healthy' or 'Infected')."],
            ["data.confidence", "number", "98.6", "Top-1 softmax confidence percentage rounded to one decimal place."],
            ["data.treatment", "string", "Detected Yellow affecting Sugarcane...", "Actionable preventive or interventional agronomic guidance message."],
            ["data.top_predictions", "array[3]", "[{crop, disease, status, confidence}, ...]", "Top-3 ranked softmax candidates enabling transparent evaluation of close classes."],
        ],
        col_widths=[1.45, 0.78, 1.85, 2.47],
        caption="Table 4.9: Verified POST /api/predict JSON Response Payload Specification",
    )

    add_h2(doc, "4.8 State Transition Diagrams")
    add_h3(doc, "4.8.1 Leaf Analysis Session State Diagram")
    add_para(
        doc,
        "Figure 4.8 traces the complete UI and backend state machine for a single leaf diagnostic interaction from "
        "initial idle dropzone through validation, preprocessing, neural inference, result display, or error recovery."
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_4_8_state_session.png"),
        "Figure 4.8: State Transition Diagram — Leaf Analysis Session Lifecycle",
        width_inches=6.35,
    )

    add_h3(doc, "4.8.2 PlantDiseaseEngine Lifecycle State Diagram")
    add_para(
        doc,
        "Figure 4.9 models internal class-level states inside backend/model_engine.py, illustrating lazy singleton "
        "loading on the first request, cached READY reuse on subsequent requests, and the dormant fallback path."
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_4_9_state_engine.png"),
        "Figure 4.9: State Transition Diagram — PlantDiseaseEngine Lifecycle",
        width_inches=6.3,
    )

    add_h2(doc, "4.9 Data Model")
    add_callout(
        doc,
        "Architectural Honesty Note — Stateless & File-Based Current Storage",
        "The current production Flask implementation (backend/app.py) is intentionally lightweight and stateless: it does "
        "NOT attach an external relational or NoSQL database server. Session scan history is held in an in-memory Python "
        "list (scan_history = [], resetting on server restart), uploaded leaf files are written to frontend/static/uploads/ "
        "(or OS temp directory on serverless hosts), and neural artifacts reside as read-only files under backend/models/. "
        "Section 4.9.1 documents both the active runtime schemas and an optional relational blueprint for future multi-user scaling.",
        bg_hex=HEX_WARN_BG,
        border_hex="B45309",
    )

    add_h3(doc, "4.9.1 Active Runtime Data Structures & Optional Persistence Entities")
    add_styled_table(
        doc,
        ["Field (In-Memory ScanRecord)", "Type", "Description (backend/app.py lines 298–308)"],
        [
            ["id", "int (Auto-inc)", "Sequential per-process identifier (next_id starting at 1)."],
            ["filename", "str", "Timestamp-prefixed Werkzeug secure_filename (YYYYMMDD_HHMMSS_<name>.<ext>)."],
            ["image_path", "str", "Relative static route (/static/uploads/<filename>) served back to browser."],
            ["crop", "str", "Balanced-parenthesis parsed crop species (e.g., Sugarcane, Corn (maize), Unknown)."],
            ["disease", "str", "Parsed pathology name (e.g., Yellow, Northern Leaf Blight, Unknown Disease)."],
            ["status", "str", "'Healthy' if healthy label detected, otherwise 'Infected'."],
            ["confidence", "float", "Top-1 softmax probability percentage rounded to 1 decimal place (0.0 – 100.0)."],
            ["treatment", "str", "Status-appropriate preventive or interventional agronomic guidance text."],
            ["created_at", "str", "Local server timestamp string (YYYY-MM-DD HH:MM:SS)."],
        ],
        col_widths=[1.75, 1.05, 3.75],
        caption="Table 4.10: Active Runtime ScanRecord Schema in backend/app.py",
    )

    add_styled_table(
        doc,
        ["Read-Only Asset File", "Format / Size", "Role & Cryptographic Hash (SHA-256)"],
        [
            ["backend/models/plantguard_efficientnet.pth", "PyTorch OrderedDict (16,700,341 B)", "Fine-tuned Epoch 8 EfficientNet-B0 weights (360 keys); SHA-256: 0fe52773ec7b34472ed2afd1242dee6cf536324ffb235cdaa8ecfba068738d00"],
            ["backend/models/class_names.json", "JSON Array (1,883 B)", "Exact 71-class alphabetical taxonomy; SHA-256: e565fae2cbaa1c6b912dac7661b007f532ebb1c9b99c252ca653a59bc2787cc1"],
            ["backend/dataset_processed/dataset_processed_manifest.csv", "CSV (28,315 rows)", "Complete offline audit lineage mapping every raw image to train/val/test/MRQ/excluded."],
        ],
        col_widths=[2.15, 1.55, 2.85],
        caption="Table 4.11: Active File-Based Model and Audit Data Assets",
    )

    add_h3(doc, "4.9.2 Design Rationale & Limitations")
    add_bullets(doc, [
        ("Rationale: ", "Eliminating a mandatory database daemon removes configuration friction for local demos, lowers memory footprint on single-node servers, and prevents long-term retention of user photographs."),
        ("Known Limitations: ", "In-memory scan_history resets when the Flask process restarts; uploaded images in local frontend/static/uploads/ are not automatically purged on a cron schedule; and multi-instance horizontal scaling would require migrating scan_history to a shared persistent store (modeled conceptually in Section 5.2)."),
    ])

    add_h2(doc, "4.10 Applied Object-Oriented Design Patterns")
    add_para(
        doc,
        "PlantGuard AI applies four well-established software design patterns to guarantee low latency, modularity, "
        "and straightforward future model upgrades without coupling web routes to neural network internals (Table 4.12)."
    )
    add_styled_table(
        doc,
        ["Design Pattern", "Where Applied", "Architectural Benefit in PlantGuard AI"],
        [
            ["Lazy Singleton Pattern", "PlantDiseaseEngine._model & _class_names", "Loads the 16.70 MB EfficientNet-B0 weights exactly once per Flask worker process, eliminating repeated disk I/O across consecutive user uploads."],
            ["Facade Pattern", "PlantDiseaseEngine.analyze_leaf()", "Hides PIL EXIF correction, tensor normalization, PyTorch device placement, softmax Top-3 extraction, and parenthesis parsing behind one clean method call."],
            ["Pipeline / Chain of Filters", "preprocess_image() Torchvision Compose", "Executes EXIF transpose, RGB conversion, Resize((224,224)), ToTensor, and ImageNet normalization in an immutable, training-aligned sequence."],
            ["Layered MVC Separation", "frontend/templates + app.py + model_engine.py", "Isolates HTML/CSS/JS views from Flask HTTP controllers and deep learning weights so future model checkpoints swap cleanly without touching UI code."],
        ],
        col_widths=[1.45, 1.85, 3.25],
        caption="Table 4.12: Software Design Patterns Applied in PlantGuard AI",
    )


# ==============================================================================
# CHAPTER 5: SECOND & THIRD DELIVERABLE — STRUCTURED APPROACH
# ==============================================================================
def build_chapter_5(doc, diag_dir):
    add_chapter(doc, "Chapter 5: Second & Third Deliverable — Structured Approach")

    add_h2(doc, "5.1 Introduction")
    add_para(
        doc,
        "Complementing the object-oriented models of Chapter 4, this chapter presents the structured systems analysis "
        "and design artifacts for PlantGuard AI: a conceptual Entity-Relationship Diagram (ERD) for optional future "
        "persistence, hierarchical Data Flow Diagrams (Context, Level 1, and Level 2), a formal operational State "
        "Transition Table, layered Architectural Design, and structured Component-Level Functional Specifications "
        "grounded directly in backend/app.py and backend/model_engine.py."
    )

    add_h2(doc, "5.2 Entity Relationship Diagram (Conceptual Persistence Blueprint)")
    add_para(
        doc,
        "Although PlantGuard AI currently executes as a stateless Flask web service with in-memory session history, "
        "Figure 5.1 specifies the normalized relational schema designed for optional future database persistence "
        "(e.g., if deployed as a multi-tenant agronomy portal)."
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_5_1_erd.png"),
        "Figure 5.1: Conceptual Entity-Relationship Diagram (ERD) — Optional Persistence Schema",
        width_inches=6.4,
    )

    add_h3(doc, "5.2.1 Entities and Attributes")
    add_styled_table(
        doc,
        ["Entity", "Key Attributes", "Primary Key"],
        [
            ["USER_SESSION", "session_id, client_ip, started_at, scan_count", "session_id"],
            ["LEAF_UPLOAD", "upload_id, session_id (FK), filename, image_path, uploaded_at", "upload_id"],
            ["DIAGNOSIS_RESULT", "result_id, upload_id (FK), model_id (FK), crop, disease, status, confidence, top3_json", "result_id"],
            ["MODEL_REGISTRY", "model_id, arch, weights_sha256, num_classes, test_macro_f1", "model_id"],
            ["CONTACT_INQUIRY", "inquiry_id, session_id (FK), sender_name, sender_email, message, dispatched_at", "inquiry_id"],
        ],
        col_widths=[1.55, 3.85, 1.15],
        caption="Table 5.1: Conceptual ERD Entities and Primary Keys",
        font_size=8.8,
    )

    add_h3(doc, "5.2.2 Cardinality Rules")
    add_bullets(doc, [
        "One USER_SESSION may submit zero or many LEAF_UPLOAD records (1 : 0..*).",
        "Each LEAF_UPLOAD produces exactly one DIAGNOSIS_RESULT upon successful inference (1 : 1).",
        "One MODEL_REGISTRY version (e.g., EfficientNet-B0 Epoch 8) evaluates zero or many DIAGNOSIS_RESULT records (1 : 0..*).",
        "One USER_SESSION may dispatch zero or many CONTACT_INQUIRY submissions (1 : 0..*).",
    ])

    add_h2(doc, "5.3 Data Flow Diagrams (Functional Model)")
    add_h3(doc, "5.3.1 Context-Level DFD (Level 0)")
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_5_2_dfd_context.png"),
        "Figure 5.2: Context-Level Data Flow Diagram (Level 0 DFD) — PlantGuard AI",
        width_inches=6.25,
    )

    add_h3(doc, "5.3.2 Level 1 DFD")
    add_para(
        doc,
        "The Level 1 DFD (Figure 5.3) decomposes PlantGuard AI into five core functional processes (1.0 Upload & "
        "Validate, 2.0 EXIF & Tensor Preprocess, 3.0 EfficientNet-B0 Inference, 4.0 Label Parsing & Treatment, and "
        "5.0 Session History & Contact Dispatch) interacting with three data stores (D1 Temp Uploads, D2 Model & "
        "Class Taxonomy, and D3 In-Memory Scan History)."
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_5_3_dfd_level1.png"),
        "Figure 5.3: Level 1 Data Flow Diagram — PlantGuard AI",
        width_inches=6.45,
    )

    add_h3(doc, "5.3.3 Level 2 DFD — Decomposition of Processes 2.0 & 3.0 (AI Diagnostic Pipeline)")
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_5_4_dfd_level2.png"),
        "Figure 5.4: Level 2 Data Flow Diagram — Preprocessing & 71-Class Neural Inference",
        width_inches=6.45,
    )

    add_h2(doc, "5.4 State Transition Table")
    add_styled_table(
        doc,
        ["Current State", "Trigger / Event", "Guard Condition", "Next State", "System Action"],
        [
            ["IDLE", "User drops/selects file", "Valid image MIME & <= 16 MB", "IMAGE_SELECTED", "Render FileReader preview card"],
            ["IDLE", "User drops/selects file", "Invalid MIME or > 16 MB", "ERROR", "Display error toast; stay on dropzone"],
            ["IMAGE_SELECTED", "User clicks Change Image", "None", "IDLE", "Clear selectedFile & reset input"],
            ["IMAGE_SELECTED", "User clicks Analyze Plant", "selectedFile != null", "VALIDATING", "Show spinning leaf loader; POST /api/predict"],
            ["VALIDATING", "Server checks allowed_file()", "Extension/MIME valid", "PREPROCESSING", "Sanitize filename; save upload; EXIF transpose"],
            ["VALIDATING", "Server checks allowed_file()", "Unsupported/corrupt file", "ERROR", "Return HTTP 400 JSON; re-show preview"],
            ["PREPROCESSING", "Tensor (1,3,224,224) ready", "Model loaded (strict=True)", "INFERRING", "Execute EfficientNet-B0 under torch.no_grad()"],
            ["INFERRING", "Softmax Top-3 computed", "Finite 71-class logits", "RESULT_DISPLAYED", "Parse labels, build treatment, log scan_history"],
            ["RESULT_DISPLAYED", "User clicks Perform New Scan", "None", "IDLE", "Hide results; reset dropzone; scroll up"],
        ],
        col_widths=[1.15, 1.30, 1.30, 1.15, 1.65],
        caption="Table 5.2: Formal Operational State Transition Table",
        font_size=8.2,
    )

    add_h2(doc, "5.5 Architectural Design")
    add_para(
        doc,
        "PlantGuard AI adopts a synchronous request-response Client-Server Web Architecture with an embedded "
        "in-process PyTorch inference tier. Static HTML5/CSS3/JS views are delivered directly by Flask, eliminating "
        "cross-origin latency and complex microservice orchestration. Loading the EfficientNet-B0 weights once as a "
        "class-level singleton (PlantDiseaseEngine._model) amortizes model initialization overhead across all "
        "subsequent /api/predict requests, yielding low-latency CPU predictions suitable for academic laptops and "
        "affordable single-container cloud deployments."
    )

    add_h3(doc, "5.5.1 Deployment Topology & Application Security Controls")
    add_para(
        doc,
        "Because web applications that accept arbitrary binary file uploads face path traversal, memory exhaustion, "
        "and deserialization risks, PlantGuard AI embeds defense-in-depth safeguards across both the Flask request "
        "boundary and the PyTorch checkpoint loader (Table 5.3)."
    )
    add_styled_table(
        doc,
        ["Security / Reliability Control", "Verified Implementation", "Threat Mitigated"],
        [
            ["Payload Size Ceiling", "Flask MAX_CONTENT_LENGTH = 16 MB + client-side size gate", "Prevents denial-of-service memory exhaustion from oversized uploads."],
            ["Extension & MIME Whitelisting", "allowed_file() restricts uploads to PNG, JPG, JPEG, WEBP, BMP", "Blocks executable scripts, archives, and non-image payloads."],
            ["Filename Sanitization", "Werkzeug secure_filename() + YYYYMMDD_HHMMSS timestamp prefix", "Prevents directory traversal (../) and accidental filename collisions."],
            ["Safe Checkpoint Deserialization", "PyTorch torch.load(..., weights_only=True) + strict=True (360 keys)", "Prevents arbitrary pickle code execution and guards against partial/wrong weight loads."],
            ["No-Cache & CORS Policy", "after_request() attaches no-store/no-cache headers and explicit methods", "Ensures fresh diagnostic responses and prevents stale browser asset caching."],
            ["Credential Externalization", "SMTP_USERNAME and SMTP_PASSWORD read strictly from environment variables", "Prevents accidental leakage of email credentials in source code."],
            ["Zero PII Persistence", "Stateless runtime with in-memory scan_history (no user-account DB)", "Minimizes data-breach surface and simplifies academic privacy compliance."],
        ],
        col_widths=[1.75, 2.35, 2.45],
        caption="Table 5.3: PlantGuard AI Deployment & Application Security Controls",
    )

    add_h2(doc, "5.6 Component-Level Functional Specification")
    add_para(
        doc,
        "Rather than exposing raw implementation code, this section specifies the functional responsibilities, input "
        "and output contracts, processing workflows, and fault-handling rules of the four core runtime components "
        "implemented across backend/app.py and backend/model_engine.py, followed by the complete Flask route table."
    )

    add_h3(doc, "5.6.1 Flask Prediction Controller (backend/app.py)")
    add_para(
        doc,
        "The prediction controller serves as the secure gateway between the browser workspace and the deep learning "
        "engine. Every uploaded leaf photograph passes through strict extension/MIME verification, filename "
        "sanitization, temporary storage, inference delegation, and transient session logging before an HTTP JSON "
        "response is emitted."
    )
    add_styled_table(
        doc,
        ["Specification Dimension", "Functional Behavior (POST /api/predict)"],
        [
            ["Inputs Accepted", "Multipart form-data upload field ('file', 'fileInput', or 'image') capped at 16 MB via Flask MAX_CONTENT_LENGTH."],
            ["Validation & Security", "Verifies non-empty filename and permitted extension (PNG, JPG, JPEG, WEBP, BMP) or image MIME type; strips unsafe characters via Werkzeug secure_filename and prefixes a server timestamp."],
            ["Processing Sequence", "Persists the sanitized image inside UPLOAD_FOLDER, delegates decoding and inference to PlantDiseaseEngine.analyze_leaf(), creates a sequential ScanRecord at scan_history[0], and increments next_id."],
            ["Output Contract", "Returns HTTP 200 JSON containing success=true, parsed crop/disease/status/confidence/treatment, top_predictions[3], and relative image_path."],
            ["Error Handling", "Returns HTTP 400 JSON for missing files, unsupported formats, or undecodable images; HTTP 503 if the model is unavailable; and HTTP 500 for unexpected internal errors without exposing stack traces."],
        ],
        col_widths=[1.75, 4.80],
        caption="Table 5.4: Component Specification — Flask Prediction Controller",
    )

    add_h3(doc, "5.6.2 EXIF-Aware 224x224 Image Preprocessing Pipeline")
    add_para(
        doc,
        "Exact numerical alignment between cloud fine-tuning and local web inference prevents silent accuracy "
        "degradation on smartphone field photos. The preprocessing component converts arbitrary camera photographs "
        "into standardized PyTorch tensors matching the Google Colab validation transform byte for byte."
    )
    add_styled_table(
        doc,
        ["Specification Dimension", "Functional Behavior (preprocess_image)"],
        [
            ["Input", "Filesystem path to a validated uploaded leaf photograph stored in UPLOAD_FOLDER."],
            ["Orientation & Channel Normalization", "Opens the file inside a safe Pillow context manager, applies ImageOps.exif_transpose() to correct portrait/landscape smartphone EXIF tags, and converts palette/alpha/grayscale modes strictly to 3-channel RGB."],
            ["Spatial & Statistical Transform", "Applies deterministic Resize((224, 224)) without aggressive center cropping, scales pixel intensities into [0.0, 1.0] via ToTensor(), and normalizes channels with ImageNet mean [0.485, 0.456, 0.406] and standard deviation [0.229, 0.224, 0.225]."],
            ["Output", "Single-sample batch float32 tensor of shape (1, 3, 224, 224) placed on the active compute device (CPU or CUDA)."],
            ["Error Handling", "Traps corrupted, truncated, or zero-byte binary files and raises a clean ValueError propagated back to the browser as HTTP 400 JSON."],
        ],
        col_widths=[1.75, 4.80],
        caption="Table 5.5: Component Specification — EXIF-Aware 224x224 Preprocessing Pipeline",
    )

    add_h3(doc, "5.6.3 Balanced Nested-Parenthesis Taxonomy Parser")
    add_para(
        doc,
        "PlantGuard AI's 71-class taxonomy contains multi-level parenthetical agricultural designations such as "
        "Northern Leaf Blight (Corn (maize)), Powdery mildew (Cherry (including sour)), and Haunglongbing (Citrus "
        "greening) (Orange). The taxonomy parser guarantees accurate crop/disease separation for every class."
    )
    add_styled_table(
        doc,
        ["Specification Dimension", "Functional Behavior (_parse_class_name)"],
        [
            ["Input", "Canonical class label string retrieved by predicted index (0–70) from backend/models/class_names.json."],
            ["Parsing Strategy", "Supports standard triple-underscore labels if present; for parenthesized labels ending in ')', scans backward from right to left while tracking parenthesis nesting depth until the matching outer opening '(' reaches depth zero."],
            ["Status Classification", "Marks status as 'Healthy' whenever the case-insensitive label contains 'healthy'; otherwise marks status as 'Infected' (including closed-set index 57 'Unknown Disease' as a precautionary warning)."],
            ["Output", "Normalized tuple (crop, disease, status) guaranteed to have balanced parentheses across all 71/71 taxonomy entries."],
            ["Edge-Case Handling", "Labels without trailing crop parentheses (such as 'Unknown Disease') map cleanly to crop='Unknown', disease='Unknown Disease', status='Infected'."],
        ],
        col_widths=[1.75, 4.80],
        caption="Table 5.6: Component Specification — Balanced Nested-Parenthesis Taxonomy Parser",
    )

    add_h3(doc, "5.6.4 Softmax Top-3 Ranking & Treatment Advisory Engine")
    add_para(
        doc,
        "The inference coordinator manages singleton weight caching, gradient-free forward propagation, Top-3 "
        "probability extraction, and human-readable agronomic advisory assembly."
    )
    add_styled_table(
        doc,
        ["Specification Dimension", "Functional Behavior (analyze_leaf)"],
        [
            ["Model Initialization", "Lazily initializes torchvision EfficientNet-B0 (1280 -> 71 head) once per server process using strict=True and weights_only=True in evaluation mode, caching the loaded model across all subsequent requests."],
            ["Forward Inference", "Executes a gradient-free forward pass over the (1, 3, 224, 224) input tensor, applies 71-way softmax activation, and selects the Top-3 ranked class probabilities."],
            ["Treatment Generation", "Generates preventive irrigation/scouting guidance for Healthy predictions and targeted containment/agronomist-consultation advice tailored to the detected crop and disease for Infected predictions."],
            ["Output", "Structured diagnostic dictionary containing primary crop, disease, status, rounded confidence %, treatment paragraph, and top_predictions list."],
            ["Reliability Safeguard", "Verifies PyTorch runtime availability locally; retains an inactive legacy fallback branch strictly for non-PyTorch lightweight environments."],
        ],
        col_widths=[1.75, 4.80],
        caption="Table 5.7: Component Specification — Softmax Top-3 Ranking & Treatment Advisory Engine",
    )

    add_h3(doc, "5.6.5 Complete Flask Web Routes & REST API Specification")
    add_para(
        doc,
        "Table 5.8 summarizes every verified web route and JSON REST endpoint implemented in backend/app.py, "
        "documenting HTTP methods, purpose, and response codes."
    )
    add_styled_table(
        doc,
        ["Endpoint / Route", "Method", "Functional Purpose", "HTTP Responses"],
        [
            ["/ , /index , /home", "GET", "Renders the primary PlantGuard AI landing page and integrated SPA sections.", "200 OK"],
            ["/howitworks , /workspace , /about , /faq , /contact", "GET", "Renders dedicated standalone HTML5 views for direct navigation and bookmarking.", "200 OK"],
            ["/page/<page_name>", "GET", "Dynamic whitelisted template route validating page_name against ALLOWED_PAGES.", "200 OK, 404"],
            ["/static/<path> & /static/uploads/<file>", "GET", "Serves static CSS/JS assets and sanitized uploaded leaf images with no-cache headers.", "200 OK, 404"],
            ["/api/predict", "POST", "Ingests uploaded leaf image, runs EXIF + 224x224 EfficientNet-B0 inference, logs scan_history, returns JSON.", "200, 400, 413, 503, 500"],
            ["/api/contact", "POST", "Validates sender name, email, and message; dispatches HTML/plain-text notification via TLS SMTP or dev log.", "200, 400, 500"],
            ["/api/stats", "GET", "Returns live session scan totals (healthy_scans, infected_scans, db_scans, display_total).", "200 OK"],
            ["/api/history", "GET", "Returns chronological list of in-memory ScanRecord objects from the active server session.", "200 OK"],
            ["/api/history/clear", "DELETE", "Clears all transient in-memory scan_history entries and resets next_id to 1.", "200 OK"],
            ["/api/history/<record_id>", "DELETE", "Removes a single scan record matching record_id from in-memory scan_history.", "200 OK, 404"],
        ],
        col_widths=[1.85, 0.65, 2.95, 1.10],
        caption="Table 5.8: Complete Flask Web Routes and REST API Endpoint Specification (backend/app.py)",
        center_cols=[1],
    )


# ==============================================================================
# CHAPTER 6: FOURTH DELIVERABLE — USER INTERFACE DESIGN
# ==============================================================================
def build_chapter_6(doc, diag_dir):
    add_chapter(doc, "Chapter 6: Fourth Deliverable — User Interface Design")

    add_h2(doc, "6.1 Introduction")
    add_para(
        doc,
        "A clear, zero-friction user interface is vital for agricultural adoption because growers and field workers "
        "frequently inspect crops outdoors on smartphones without specialized technical training. PlantGuard AI's "
        "frontend employs a cohesive botanical glassmorphism aesthetic (forest-green accents, clean Inter typography, "
        "Font Awesome 6.5 icons, high-contrast status badges, and responsive flex/grid layouts) implemented purely "
        "with HTML5, Vanilla CSS3, and ES6+ JavaScript."
    )
    add_para(
        doc,
        "Deliverable 4 documents the complete UI architecture across four core artifacts: the hierarchical Site Map "
        "(Section 6.2), the 6-screen Storyboard and UI Element Index (Section 6.3), the hub-and-spoke Navigational "
        "Map (Section 6.4), and the end-to-end UI Traceability Matrix (Section 6.5)."
    )

    add_h2(doc, "6.2 Site Map")
    add_para(
        doc,
        "PlantGuard AI organizes all functionality around a shallow, single-level hub anchored at Home (/). Users "
        "can either scroll smoothly through integrated SPA sections (#home, #howitworks, #workspace, #about, #faq, "
        "#contact) or navigate directly to standalone Flask-rendered views (/workspace, /howitworks, /about, /faq, "
        "/contact). Figure 6.1 depicts the complete site hierarchy."
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_6_1_sitemap.png"),
        "Figure 6.1: Site Map — PlantGuard AI Web Application Structure",
        width_inches=6.4,
    )

    add_h2(doc, "6.3 Storyboards & Real Application Screenshots")
    add_para(
        doc,
        "Figures 6.2 through 6.6 present authentic screenshots captured directly from the live running PlantGuard AI "
        "web application (Flask backend + fine-tuned Epoch 8 EfficientNet-B0 model) executing an end-to-end "
        "diagnostic scan on an untouched test leaf image (Yellow (Sugarcane)) alongside the interactive workflow "
        "simulator, upload dropzone, and contact support view."
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_6_2_storyboards.png"),
        "Figure 6.2: PlantGuard AI Real Working UI Storyboard — Six-Screen Diagnostic User Journey",
        width_inches=6.5,
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_6_3_live_preview.png"),
        "Figure 6.3: Live Application Screenshots — Landing Hero & Uploaded Leaf Preview Card",
        width_inches=6.5,
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_6_4_live_diagnosis.png"),
        "Figure 6.4: Live PyTorch EfficientNet-B0 Diagnosis Output (Sugarcane Yellow — 98.6% Confidence, Treatment & Top-3)",
        width_inches=6.3,
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_6_5_live_workflow_upload.png"),
        "Figure 6.5: Live Application Screenshots — Interactive 5-Stage Workflow Simulator & Upload Dropzone",
        width_inches=6.5,
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_6_6_live_contact.png"),
        "Figure 6.6: Live Application Screenshot — Contact & Feedback Support Interface (/contact)",
        width_inches=6.2,
    )
    add_bullets(doc, [
        ("Screen 1 — Landing Hero (home.html): ", "Displays sticky navigation bar, project title, primary 'Launch Workspace' and 'Watch Procedure' CTAs, and live glassmorphic telemetry cards."),
        ("Screen 2 — Interactive 5-Stage Workflow Simulator (/howitworks): ", "Auto-plays a looping 5-step visual walkthrough (Open -> Select -> Preview -> AI Analyze -> Output) with synchronized timeline pills."),
        ("Screen 3 — Upload Dropzone (/workspace): ", "Accepts click-to-browse or drag-and-drop leaf images (JPG, PNG, JPEG, WEBP, BMP <= 16 MB) with immediate client-side MIME/size checks."),
        ("Screen 4 — Local Leaf Preview (#previewCard): ", "Renders the chosen test sugarcane leaf immediately in-browser via FileReader alongside 'Change Image' and 'Analyze Plant' controls."),
        ("Screen 5 — Live PyTorch Diagnostic Dashboard (#resultSection): ", "Displays live EfficientNet-B0 output (Status: Infected, Crop: Sugarcane, Disease: Yellow, Confidence: 98.6% animated bar), Actionable Treatment Recommendation, Probabilistic Top-3 Predictions (#1 Yellow 98.6%, #2 Unknown Disease 0.1%, #3 Healthy 0.1%), and 'Perform New Scan' button."),
        ("Screen 6 — Contact & Feedback (/contact): ", "Provides direct user inquiry form connected to POST /api/contact with client validation and SMTP notification dispatch."),
    ])

    add_styled_table(
        doc,
        ["UI Component ID", "Element Type", "DOM Element / Icon", "Functional Purpose"],
        [
            ["UI-001", "Navigation Bar", "nav.navbar / #burgerBtn / #navLinks", "Responsive desktop & mobile navigation with ScrollSpy active highlighting."],
            ["UI-002", "Workflow Player", "#workflowSimBox / #simStage1..5", "Interactive 5-stage visual walkthrough of the diagnostic workflow."],
            ["UI-003", "Upload Dropzone", "#dropZone / #file / #browseBtn", "Drag-and-drop and file-picker leaf ingestion with <= 16 MB validation."],
            ["UI-004", "Preview Card", "#previewCard / #changeBtn / #analyzeBtn", "Local FileReader image preview and explicit analysis trigger."],
            ["UI-005", "Loading Indicator", "#loadingSection / .progress-fill", "Visual feedback during asynchronous POST /api/predict inference."],
            ["UI-006", "Result Dashboard", "#resultSection / #status / #crop / #disease / #confidence", "Displays primary diagnosis, confidence progress bar, treatment card, and Top-3 list."],
            ["UI-007", "Toast Alert System", ".toast (success / error / info)", "Non-blocking feedback banners for validation errors, healthy/infected alerts, and contact dispatch."],
            ["UI-008", "Contact Form", "#contactForm / #userName / #userEmail / #userMsg", "Client-validated inquiry submission connected to POST /api/contact."],
        ],
        col_widths=[0.95, 1.25, 1.85, 2.50],
        caption="Table 6.1: Screen Element Index — PlantGuard AI UI Component Legend",
        center_cols=[0],
    )

    add_h3(doc, "6.3.1 User Interface Usability, Accessibility & Responsive Design Principles")
    add_para(
        doc,
        "Field usability was prioritized throughout frontend styling and interaction design so farmers operating "
        "under outdoor glare or on small smartphone screens can interpret diagnoses reliably. Table 6.2 summarizes "
        "the six core human-computer interaction principles verified in the live interface."
    )
    add_styled_table(
        doc,
        ["Design Principle", "Implementation in PlantGuard AI Frontend", "User Benefit"],
        [
            ["Three-Click Diagnostic Flow", "Select/Drop -> Preview -> Analyze Plant requires zero login or multi-step wizard navigation.", "Minimizes onboarding friction for rural growers and first-time users."],
            ["Color-Blind-Safe Status Coding", "Combines green/red status pills with explicit text labels ('Healthy' / 'Infected') and semantic Font Awesome icons.", "Ensures diagnostic status remains unambiguous under bright sunlight or color-vision deficiency."],
            ["Immediate Local Feedback", "Client-side FileReader preview renders before upload; animated progress bar indicates active server inference.", "Confirms framing accuracy before network dispatch and prevents double submissions."],
            ["Diagnostic Transparency", "Displays both the primary prediction confidence bar and the ranked Top-3 softmax alternatives.", "Helps agronomists recognize closely competing intra-crop diseases (e.g., Pumpkin or Rice leaf spots)."],
            ["Responsive Breakpoints", "Fluid CSS3 grid/flex cards and collapsible hamburger navigation (#burgerBtn) adapt from 360 px mobile screens to widescreen monitors.", "Delivers consistent readability across smartphones, tablets, and desktop workstations."],
            ["Graceful Error Recovery", "Non-blocking toast notifications report format/size rejections while keeping workspace controls active.", "Users correct invalid uploads immediately without losing page context."],
        ],
        col_widths=[1.55, 2.65, 2.35],
        caption="Table 6.2: User Interface Usability, Accessibility, and Responsive Design Principles",
    )

    add_h3(doc, "6.3.2 Page-by-Page Functional Interface Specification")
    add_para(
        doc,
        "Table 6.3 documents the six HTML5 presentation templates served by Flask, mapping each screen to its "
        "primary interactive widgets, backend bindings, and mobile-responsive behavior."
    )
    add_styled_table(
        doc,
        ["HTML5 View / Route", "Primary Interactive Controls", "API / JS Binding", "Responsive Behavior"],
        [
            ["home.html ( / )", "Sticky navbar, hero CTA buttons ('Launch Workspace', 'Watch Procedure'), live scan counters.", "GET /api/stats, ScrollSpy navigation", "Collapses navbar into hamburger drawer; stacks hero cards vertically on mobile."],
            ["howitworks.html (/howitworks)", "Auto-looping 5-stage visual walkthrough simulator with synchronized timeline indicator pills.", "initProcedureSimulator() in script.js", "Scales stage viewport and wraps stage pills into compact horizontal rows."],
            ["workspace.html (/workspace)", "Drag-and-drop dropzone, Browse button, local preview card, loading bar, diagnosis/Top-3 cards.", "FileReader API + POST /api/predict", "Single-column fluid cards ensuring full readability of confidence bar and treatment text."],
            ["about.html (/about)", "Architecture overview cards, EfficientNet-B0 metrics summary, and 20-crop mission statement.", "Static Jinja template render", "Responsive multi-column CSS grid collapsing cleanly to 1 column below 768 px."],
            ["faq.html (/faq)", "Expandable agricultural usage, photo quality, supported formats, and privacy answers.", "DOM accordion / semantic cards", "Generous touch padding and clear typography for smartphone field reading."],
            ["contact.html (/contact)", "Validated Name, Email, Message inputs and Submit button with feedback toast alerts.", "POST /api/contact (JSON / Form)", "Full-width stacked input fields with keyboard focus rings and clear error prompts."],
        ],
        col_widths=[1.35, 2.00, 1.40, 1.80],
        caption="Table 6.3: Page-by-Page Functional Interface and Responsive Layout Specification",
    )

    add_h2(doc, "6.4 Navigational Map")
    add_para(
        doc,
        "PlantGuard AI implements a shallow hub-and-spoke navigational topology (Figure 6.7). Every feature is "
        "reachable within one or two clicks from the sticky navigation bar, and the workspace loops cleanly back to "
        "the upload dropzone via 'Perform New Scan' without requiring browser refreshes."
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_6_3_nav_map.png"),
        "Figure 6.7: Navigational Map — PlantGuard AI Web Application Workflow",
        width_inches=6.35,
    )

    add_h2(doc, "6.5 UI Traceability Matrix")
    add_styled_table(
        doc,
        ["Feature", "UC ID", "UI ID", "Priority", "API / Route", "Storage / Asset", "Dependent Modules"],
        [
            ["Landing & Navigation", "UC-08", "UI-001", "Medium", "GET / , /home", "Static Templates", "app.py, NavigationController"],
            ["Workflow Simulator", "UC-08", "UI-002", "Medium", "GET /howitworks", "Static Assets", "initProcedureSimulator()"],
            ["Leaf Upload & Check", "UC-01, UC-06", "UI-003", "Highest", "POST /api/predict", "TempUploadStore", "handleSelectedFile(), allowed_file()"],
            ["Local Leaf Preview", "UC-01", "UI-004", "Medium", "Client FileReader", "Browser Memory", "WorkspaceUI (script.js)"],
            ["EXIF + AI Inference", "UC-02, UC-03", "UI-005", "Highest", "POST /api/predict", "ModelCheckpointStore", "PlantDiseaseEngine, EfficientNet-B0"],
            ["Result, Top-3 & Advice", "UC-04, UC-05", "UI-006", "Highest", "POST /api/predict", "class_names.json", "displayResults(), _parse_class_name()"],
            ["Telemetry & History", "UC-07", "UI-007", "Medium", "GET /api/stats, /api/history", "InMemoryScanHistory", "loadDashboardStats(), app.py"],
            ["Contact & Feedback", "UC-09", "UI-008", "Lowest", "POST /api/contact", "SMTP / Dev Log", "initContactForm(), dispatch_feedback_email()"],
        ],
        col_widths=[1.15, 0.72, 0.58, 0.65, 1.15, 1.05, 1.25],
        caption="Table 6.4: End-to-End UI Traceability Matrix — PlantGuard AI",
        center_cols=[1, 2, 3],
    )
