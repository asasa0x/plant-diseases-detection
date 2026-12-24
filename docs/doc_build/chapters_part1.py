"""
PlantGuard AI FYP Documentation — Part 1:
  - Front Matter (Cover Page with exact College Logo, Revision History, Distribution List,
    Abstract, Dynamic Word TOC, List of Figures, List of Tables)
  - Chapter 1: Introduction (1.1 – 1.8)
  - Chapter 2: First Deliverable — Planning & Feasibility (2.1 – 2.5, verified CPM/FP/COCOMO)
  - Chapter 3: Second Deliverable — Object-Oriented Requirements (3.1 – 3.2.12)
"""

import json
import os
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from doc_helpers import (
    HEX_PRIMARY, HEX_SECONDARY, HEX_CRIT_ROW, HEX_ZEBRA, HEX_WARN_BG,
    RGB_PRIMARY, RGB_SECONDARY, RGB_BODY, RGB_MUTED,
    add_chapter, add_h2, add_h3, add_para, add_bullets,
    add_styled_table, add_plain_template_table, add_figure, add_callout, add_toc_placeholder,
)
from generate_diagrams import compute_cpm

MEMBERS_STR = "Huma Mumtaz, Mahnoor Nadeem & Sahil Azhar"
SUPERVISOR_STR = "Hafiz Muhammad Imran"
SESSION_STR = "December 2026 (Batch 2022–2026)"
PROJECT_TITLE = "PlantGuard AI — Multi-Crop Plant Leaf Disease Detection System"


def build_front_matter(doc, logo_path, figures_list, tables_list):
    # ------------------------------------------------------------------
    # PAGE 1: COVER PAGE — STRICTLY LOGO + COLLEGE & DEPARTMENT NAME ONLY
    # (Matches Page 1 of Reference PDF exactly)
    # ------------------------------------------------------------------
    p_top = doc.add_paragraph()
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_top.paragraph_format.space_before = Pt(110)
    p_top.paragraph_format.space_after = Pt(28)
    p_top.add_run().add_picture(logo_path, width=Inches(3.0))

    def cover_line(text, size, bold=True, color=RGB_BODY, space_after=8):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(text)
        r.font.name = "Calibri"
        r.font.size = Pt(size)
        r.bold = bold
        r.font.color.rgb = color
        return p

    cover_line("Department of Information Technology", 18, True, RGB_BODY, 8)
    cover_line("Govt. Ambala Muslim Graduate College, Sargodha", 15, True, RGB_BODY, 6)
    cover_line("(Affiliated with University of Sargodha)", 13, True, RGB_BODY, 0)

    # ------------------------------------------------------------------
    # PAGE 2: EXACT TEMPLATE STYLE — REVISION HISTORY & DISTRIBUTION LIST
    # Matches uploaded reference screenshot (grey headers, black borders, clean blank rows)
    # ------------------------------------------------------------------
    doc.add_page_break()

    p_rh = doc.add_paragraph()
    p_rh.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_rh.paragraph_format.space_before = Pt(18)
    p_rh.paragraph_format.space_after = Pt(14)
    r_rh = p_rh.add_run("Revision History:")
    r_rh.font.name = "Calibri"
    r_rh.font.size = Pt(12)
    r_rh.bold = True
    r_rh.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    add_plain_template_table(
        doc,
        ["Date", "Version", "Description of Change", "Author"],
        [
            ["", "", "", ""],
            ["", "", "", ""],
        ],
        col_widths=[1.30, 0.85, 2.30, 1.50],
        left_indent_in=0.55,
        row_height_in=0.34,
        hdr_height_in=0.52,
    )

    p_dl = doc.add_paragraph()
    p_dl.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_dl.paragraph_format.space_before = Pt(36)
    p_dl.paragraph_format.space_after = Pt(14)
    r_dl = p_dl.add_run("Distribution List:")
    r_dl.font.name = "Calibri"
    r_dl.font.size = Pt(12)
    r_dl.bold = True
    r_dl.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    add_plain_template_table(
        doc,
        ["Recipient", "Role / Designation", "Office", "Contact Details"],
        [
            ["", "", "", ""],
        ],
        col_widths=[1.30, 1.85, 1.15, 1.65],
        left_indent_in=0.55,
        row_height_in=0.34,
        hdr_height_in=0.52,
    )

    # ------------------------------------------------------------------
    # PAGE 3: ABSTRACT
    # ------------------------------------------------------------------
    doc.add_page_break()
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_abs.paragraph_format.space_before = Pt(12)
    p_abs.paragraph_format.space_after = Pt(14)
    r_abs = p_abs.add_run("Abstract")
    r_abs.font.name = "Calibri"
    r_abs.font.size = Pt(16)
    r_abs.bold = True
    r_abs.font.color.rgb = RGB_PRIMARY

    add_para(
        doc,
        "Crop leaf infections caused by fungal, bacterial, and viral pathogens impose severe annual yield losses "
        "on smallholder and commercial farms worldwide. Conventional visual scouting is slow, error-prone across "
        "visually similar foliar symptoms, and frequently inaccessible in rural agricultural regions, leading to "
        "delayed treatment or excessive pesticide usage."
    )
    add_para(
        doc,
        "This Final Year Project presents PlantGuard AI, a web-based deep learning diagnostic platform engineered "
        "to classify multi-crop plant leaf diseases from ordinary digital photographs. Built on a PyTorch "
        "EfficientNet-B0 convolutional neural network, a Python Flask REST backend, and a responsive HTML5/CSS3/"
        "JavaScript single-page interface, the system supports 71 diagnostic categories spanning 20 distinct crop "
        "species alongside a dedicated Unknown Disease class. Upon uploading a leaf photograph, the backend "
        "validates the file format, corrects camera EXIF orientation, resizes and normalizes the image to 224x224 "
        "RGB tensors, and returns the predicted crop, disease condition, health status, confidence percentage, "
        "top-3 probabilistic rankings, and targeted agronomic guidance."
    )
    add_para(
        doc,
        "A six-phase dataset quality and leakage audit transformed 28,315 raw images into a verified, leak-free "
        "26,494-image benchmark (19,248 train, 3,627 validation, and 3,619 test images) with zero cross-split "
        "source-leaf overlap. Using a deterministic ClassBalancedEpochSampler (K = 280 samples per class per epoch) "
        "and full-network mixed-precision fine-tuning on an NVIDIA Tesla T4 GPU for 10 epochs, the selected Epoch 8 "
        "checkpoint achieved 96.94% validation accuracy (0.9710 Macro F1) and 96.96% independent test accuracy "
        "(0.9696 Macro F1), with 33 of 71 classes reaching 100% test F1—a substantial improvement over the original "
        "frozen-backbone baseline (86.04% original validation accuracy; 90.43% on cleaned validation data). "
        "Verified end-to-end backend alignment and IEEE Std 829 testing confirm that PlantGuard AI delivers fast, "
        "accessible, and dependable automated crop health screening for farmers, extension workers, and researchers."
    )

    # ------------------------------------------------------------------
    # PAGE 4+: HYPERLINKED TABLE OF CONTENTS
    # ------------------------------------------------------------------
    doc.add_page_break()
    add_h2(doc, "Table of Contents")
    add_para(
        doc,
        "(Clickable Hyperlinked Table of Contents — Ctrl+Click any heading in Microsoft Word to jump directly to "
        "that section. Press Ctrl+A then F9 in Word to refresh exact page numbers automatically.)",
        italic=True,
        space_after=6,
    )
    add_toc_placeholder(doc)

    # ------------------------------------------------------------------
    # PAGE IMMEDIATELY AFTER TABLE OF CONTENTS: PROJECT SUBMISSION & TEAM DETAILS
    # ------------------------------------------------------------------
    doc.add_page_break()
    add_h2(doc, "Project Submission & Team Details")
    add_styled_table(
        doc,
        ["Field", "Details"],
        [
            ["Project Title", PROJECT_TITLE],
            ["Supervised By / Project Manager", SUPERVISOR_STR],
            ["Platform", "Web Application (Python Flask + HTML5/CSS3/JS + PyTorch EfficientNet-B0)"],
            ["Submission Date / Session", SESSION_STR],
        ],
        col_widths=[2.10, 4.45],
        font_size=9.2,
    )

    add_h3(doc, "Submitted By (Project Members)")
    add_styled_table(
        doc,
        ["Sr#", "Student Name", "Registration #", "Roll #", "Signature"],
        [
            ["1", "Huma Mumtaz", "", "", ""],
            ["2", "Mahnoor Nadeem", "", "", ""],
            ["3", "Sahil Azhar", "", "", ""],
        ],
        col_widths=[0.50, 2.05, 1.40, 1.35, 1.25],
        center_cols=[0],
        font_size=9.2,
    )

    doc.add_page_break()
    add_h2(doc, "List of Figures")
    add_styled_table(
        doc,
        ["Figure #", "Figure Title", "Section"],
        figures_list,
        col_widths=[1.05, 4.45, 1.05],
        center_cols=[0, 2],
        font_size=8.8,
    )

    add_h2(doc, "List of Tables")
    add_styled_table(
        doc,
        ["Table #", "Table Title", "Section"],
        tables_list,
        col_widths=[1.05, 4.45, 1.05],
        center_cols=[0, 2],
        font_size=8.8,
    )


# ==============================================================================
# CHAPTER 1: INTRODUCTION
# ==============================================================================
def build_chapter_1(doc, diag_dir):
    add_chapter(doc, "Chapter 1: Introduction")

    add_h2(doc, "1.1 Introduction")
    add_para(
        doc,
        "PlantGuard AI is an artificial intelligence-powered web application developed to automate the identification "
        "of foliar plant diseases across diverse agricultural crops. By uniting modern computer vision, deep "
        "transfer learning, and lightweight web engineering, the platform transforms any smartphone or desktop "
        "browser into an immediate plant pathology screening assistant."
    )
    add_para(
        doc,
        "Agricultural productivity depends heavily on early detection of fungal blights, leaf spots, powdery "
        "mildews, bacterial cankers, and viral mosaics. When growers rely solely on unaided visual inspection or "
        "wait days for laboratory diagnostics, infectious diseases spread rapidly across fields and prompt "
        "indiscriminate chemical spraying. PlantGuard AI addresses this bottleneck by executing a custom-fine-tuned "
        "PyTorch EfficientNet-B0 neural network across 71 distinct classes (covering 20 economically vital crop "
        "species in healthy and diseased states plus an Unknown Disease category)."
    )
    add_para(
        doc,
        "The application follows a decoupled client-server architecture. A Python Flask backend (backend/app.py) "
        "exposes RESTful endpoints for leaf image upload, inference, session telemetry, and contact dispatch, while "
        "the inference engine (backend/model_engine.py) executes EXIF orientation correction, 224x224 tensor "
        "standardization, softmax ranking, balanced nested-parenthesis label parsing, and treatment generation. "
        "The responsive frontend—authored in HTML5, Vanilla CSS3, and ES6+ JavaScript—enables instant drag-and-drop "
        "image selection, local previewing, and clear diagnostic visualization without requiring any client-side "
        "software installation."
    )
    add_para(
        doc,
        "From a deep learning engineering standpoint, selecting EfficientNet-B0 reflects an intentional balance "
        "between predictive capacity and practical deployment footprint. Unlike heavyweight legacy convolutional "
        "architectures that exceed 100–500 MB on disk and require dedicated server GPUs for acceptable response "
        "times, EfficientNet-B0 applies compound scaling across network depth, channel width, and input resolution "
        "(224x224 pixels) within just 4,098,499 parameters (16.70 MB serialized checkpoint). Combined with mobile "
        "inverted bottleneck convolution (MBConv) blocks and squeeze-and-excitation channel recalibration, the "
        "network extracts fine-grained foliar lesion textures—such as tiny rust pustules, concentric blight rings, "
        "and mosaic mottling—while running comfortably on standard CPU hardware."
    )

    add_h2(doc, "1.2 Project Title")
    add_para(doc, PROJECT_TITLE, bold_prefix="Title: ")

    add_h2(doc, "1.3 Project Overview Statement")
    add_styled_table(
        doc,
        ["Field", "Project Details"],
        [
            ["Project Title", PROJECT_TITLE],
            ["Project Manager / Supervisor", SUPERVISOR_STR],
            ["Project Members", "1. Huma Mumtaz (Reg#: ____________ | Roll#: ____________)\n2. Mahnoor Nadeem (Reg#: ____________ | Roll#: ____________)\n3. Sahil Azhar (Reg#: ____________ | Roll#: ____________)"],
            ["Project Goal", "Develop an accurate, fast, and user-friendly web-based AI diagnostic system capable of identifying plant leaf diseases across 71 classes (20 crop species + Unknown Disease) and providing actionable agronomic recommendations."],
            ["Core Objectives", "1. Curate and verify a leak-free, quality-audited multi-crop leaf dataset (26,494 images across 71 classes).\n2. Fine-tune EfficientNet-B0 using class-balanced sampling (K=280) to exceed 95% independent test accuracy and Macro F1.\n3. Deliver sub-second web inference via a lightweight Python Flask REST API and responsive SPA interface.\n4. Validate preprocessing parity, label parsing, error handling, and robustness under IEEE Std 829 testing."],
            ["Project Success Criteria", "Achieve >= 90% Macro F1 on an independent leak-free test split (exceeded at 96.96% accuracy / 0.9696 Macro F1), maintain 100% preprocessing parity between training and deployment, pass all 8 IEEE 829 system test cases with zero open critical defects, and preserve original baseline weights intact."],
            ["Assumptions, Risks & Obstacles", "Assumptions: Users possess a smartphone or computer with a modern browser and clear leaf photos. Key Risks: Visual overlap among intra-crop Pumpkin and Rice diseases, smartphone EXIF rotation artifacts, and out-of-distribution non-leaf uploads (mitigated via EXIF transpose, Unknown Disease class at index 57, and transparent documentation of limitations)."],
            ["Organization", "Department of Information Technology, Govt. Ambala Muslim Graduate College, Sargodha (Affiliated with University of Sargodha)"],
            ["Type of Project", "Software Development & Applied Deep Learning"],
            ["Target End Users", "Farmers, agricultural extension officers, agronomists, greenhouse operators, plant pathology students, and home gardeners."],
            ["Platform", "Web Application (Python Flask Backend + HTML5/CSS3/JS Frontend + PyTorch EfficientNet-B0)"],
            ["Submission Date / Session", SESSION_STR],
        ],
        col_widths=[1.85, 4.70],
        caption="Table 1.1: Project Overview Statement — PlantGuard AI",
        font_size=9.0,
    )

    add_h2(doc, "1.4 Project Goals & Objectives")
    add_para(
        doc,
        "The overarching goal of PlantGuard AI is to bridge the accessibility gap between advanced computer vision "
        "research and practical field-level agriculture. Rather than requiring expensive laboratory equipment or "
        "specialist software, growers can upload a photograph taken on any standard camera and receive immediate "
        "disease identification backed by calibrated deep learning confidence scores."
    )
    add_bullets(doc, [
        ("High Multi-Crop Accuracy: ", "Fine-tune a compact PyTorch EfficientNet-B0 classifier across 71 classes (20 crops + Unknown Disease) to achieve strong generalization on clean, leak-free test imagery (attaining 96.96% test accuracy and 0.9696 Macro F1)."),
        ("Leak-Free Data Hygiene: ", "Eliminate cross-split perceptual duplicates, malformed metadata, grayscale corruption, and orientation defects through a reproducible six-phase dataset audit."),
        ("Balanced Learning Without Disk Bloat: ", "Guarantee equal per-class representation (280 samples per class per epoch) via a deterministic PyTorch sampler with zero physical image duplication."),
        ("Responsive Browser Workflow: ", "Provide an intuitive drag-and-drop workspace featuring local image preview, animated scanning status, top-3 ranked predictions, and immediate treatment guidance."),
        ("Reliable Error & Security Handling: ", "Enforce file-format validation, 16 MB upload caps, filename sanitization, EXIF orientation correction, and graceful HTTP 400 error responses for corrupted uploads."),
    ])

    add_h2(doc, "1.5 High-Level System Components")
    add_para(
        doc,
        "PlantGuard AI is organized into cleanly separated frontend, backend, model inference, and offline training "
        "directories. Separating presentation templates from Flask API controllers and PyTorch weights simplifies "
        "testing, deployment, and future model upgrades."
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_1_1_architecture.png"),
        "Figure 1.1: PlantGuard AI Five-Layer System Architecture",
        width_inches=6.4,
    )
    add_bullets(doc, [
        ("Presentation Layer (frontend/): ", "Consists of semantic HTML5 templates (home.html, workspace.html, howitworks.html, about.html, faq.html, contact.html), custom glassmorphism CSS3 (style.css), and an asynchronous ES6+ controller (script.js) handling drag-and-drop ingestion, FileReader preview, Fetch API calls, animated workflow simulation, and toast alerts."),
        ("Flask REST API Layer (backend/app.py & backend/run.py): ", "Serves web routes and JSON endpoints (/api/predict, /api/stats, /api/history, /api/contact), validates uploaded extensions and 16 MB size ceilings, sanitizes filenames with Werkzeug secure_filename, records in-memory session scans, and dispatches contact notifications via Python smtplib."),
        ("Preprocessing & Inference Engine (backend/model_engine.py): ", "Implements the PlantDiseaseEngine class, lazily loading the verified 360-key EfficientNet-B0 state dictionary under strict=True and weights_only=True. Applies ImageOps.exif_transpose(), RGB conversion, Resize((224, 224)), ImageNet normalization, softmax top-3 extraction, balanced nested-parenthesis label parsing, and health/treatment generation."),
        ("Offline Training & Audit Pipeline (training/ & evaluation/): ", "Houses the deterministic ClassBalancedEpochSampler (training/sampler.py), reproducible Colab GPU pipeline (training/train_colab.py, PlantGuard_FineTuning.ipynb), baseline evaluation suite (evaluation/), and immutable backups (baseline_backup/)."),
    ])

    add_h3(doc, "1.5.1 Workspace Directory & Module Organization")
    add_para(
        doc,
        "Table 1.2 documents the verified project workspace layout separating runtime application modules, "
        "serialized neural weights, immutable dataset backups, cleaned training splits, and evaluation artifacts."
    )
    add_styled_table(
        doc,
        ["Directory / File", "Layer", "Verified Engineering Responsibility"],
        [
            ["backend/app.py", "Web API Controller", "Flask WSGI server exposing HTML routes, upload validation (<=16 MB), /api/predict, /api/stats, /api/history, and SMTP /api/contact."],
            ["backend/model_engine.py", "AI Inference Engine", "Lazy singleton EfficientNet-B0 loader (strict=True, weights_only=True), EXIF + Resize((224,224)) preprocessing, Top-3 softmax, and balanced parenthesis parser."],
            ["backend/run.py", "Application Entry", "Localhost Flask development launcher initializing the server cleanly on port 5000."],
            ["backend/models/plantguard_efficientnet.pth", "Model Weights", "Deployed Epoch 8 fine-tuned checkpoint (16,700,341 bytes; 360 state-dict keys; SHA-256 0fe527...8d00)."],
            ["backend/models/plantguard_efficientnet_old_backup.pth", "Baseline Backup", "Preserved original frozen-backbone baseline checkpoint (16,693,455 bytes; SHA-256 d8cbe0...013b)."],
            ["backend/models/class_names.json", "Class Taxonomy", "Canonical 71-entry ordered label list mapping neural output indices 0–70 to exact crop and pathology strings."],
            ["backend/dataset/ & baseline_backup/", "Immutable Source", "Read-only original 28,315-image repository (6.412 GB) and Phase 0 SHA-256 baseline manifest retained untouched for auditability."],
            ["backend/dataset_processed/", "Cleaned Dataset", "Verified leak-free 26,494-image RGB dataset (711.23 MB: 19,248 train, 3,627 val, 3,619 test) with full lineage manifest."],
            ["frontend/templates/ & frontend/static/", "Presentation Tier", "Six semantic HTML5 pages, glassmorphism CSS3 design system, ES6+ interactive controller, and transient upload directory."],
            ["training/ & evaluation/", "ML Ops & Audit", "Deterministic ClassBalancedEpochSampler (K=280), Google Colab Tesla T4 training scripts/notebook, and baseline evaluation logs."],
        ],
        col_widths=[2.15, 1.25, 3.15],
        caption="Table 1.2: Workspace Directory Structure and Verified Module Responsibilities",
    )

    add_h3(doc, "1.5.2 Supported Crop & Pathology Taxonomy (20 Crops, 71 Classes)")
    add_para(
        doc,
        "PlantGuard AI covers 71 distinct classes verified directly against backend/models/class_names.json, "
        "spanning 20 widely cultivated fruit, vegetable, cereal, and cash-crop species plus one closed-set "
        "Unknown Disease class (index 57). Table 1.3 lists every supported crop group and its exact diagnostic categories."
    )
    add_styled_table(
        doc,
        ["#", "Crop Species", "Classes", "Exact Supported Disease & Healthy Categories (class_names.json)"],
        [
            ["1", "Apple", "4", "Apple scab, Black rot, Cedar apple rust, healthy"],
            ["2", "Blueberry", "1", "healthy"],
            ["3", "Cauliflower", "2", "Black Rot, Healthy"],
            ["4", "Cherry (including sour)", "2", "Powdery mildew, healthy"],
            ["5", "Corn (maize)", "4", "Cercospora leaf spot Gray leaf spot, Common rust, Northern Leaf Blight, healthy"],
            ["6", "Cotton", "5", "Aphids, Bacterial Blight, Healthy, Powdery Mildew, Target spot"],
            ["7", "Grape", "4", "Black rot, Esca (Black Measles), Leaf blight (Isariopsis Leaf Spot), healthy"],
            ["8", "Jackfruit", "3", "Algal Leaf Spot, Black Spot, Healthy"],
            ["9", "Mango", "8", "Anthracnose, Bacterial Canker, Cutting Weevil, Die Back, Gall Midge, Healthy, Powdery Mildew, Sooty Mould"],
            ["10", "Orange", "1", "Haunglongbing (Citrus greening)"],
            ["11", "Peach", "2", "Bacterial spot, healthy"],
            ["12", "Pepper, bell", "2", "Bacterial spot, healthy"],
            ["13", "Potato", "3", "Early blight, Late blight, healthy"],
            ["14", "Pumpkin", "5", "Bacterial Leaf Spot, Downy Mildew, Healthy Leaf, Mosaic Disease, Powdery Mildew"],
            ["15", "Raspberry", "1", "healthy"],
            ["16", "Rice", "4", "BrownSpot, Healthy, Hispa, LeafBlast"],
            ["17", "Soybean", "1", "healthy"],
            ["18", "Strawberry", "2", "Leaf scorch, healthy"],
            ["19", "Sugarcane", "6", "BacterialBlights, Healthy, Mosaic, RedRot, Rust, Yellow"],
            ["20", "Tomato", "10", "Bacterial spot, Early blight, Late blight, Leaf Mold, Septoria leaf spot, Spider mites Two-spotted spider mite, Target Spot, Tomato Yellow Leaf Curl Virus, Tomato mosaic virus, healthy"],
            ["21", "Out-of-Scope / Fallback", "1", "Unknown Disease (Class Index 57 — precautionary alert for unrecognized foliar symptoms)"],
            ["**TOTAL**", "**20 Crops + Unknown**", "**71**", "**All 71 classes verified across train (19,248), val (3,627), and test (3,619) splits**"],
        ],
        col_widths=[0.42, 1.50, 0.65, 3.98],
        caption="Table 1.3: Complete 20-Crop, 71-Class Diagnostic Taxonomy of PlantGuard AI",
        center_cols=[0, 2],
    )

    add_h2(doc, "1.6 Gantt Chart")
    add_para(
        doc,
        "The project schedule spans 32 weeks across two academic semesters (February 2026 to December 2026), "
        "aligning directly with the Phase 1–4 milestones in Section 2.1.4 and the Critical Path Method (CPM) "
        "dependencies in Sections 2.4 and 2.5."
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_1_2_gantt.png"),
        "Figure 1.2: PlantGuard AI 32-Week Project Gantt Chart (Feb 2026 – Dec 2026)",
        width_inches=6.4,
    )

    add_h2(doc, "1.7 Hardware and Software Specification")
    add_h3(doc, "1.7.1 Hardware Specification")
    add_styled_table(
        doc,
        ["Component", "Development / Local Inference", "Cloud GPU Model Fine-Tuning (Colab)"],
        [
            ["Processor (CPU)", "Multi-core x86-64 CPU (Intel Core i5 / Ryzen 5 or higher)", "Google Colab 2-vCPU Xeon Runtime"],
            ["Graphics (GPU)", "Not required for CPU inference (~0.15–0.5s/image)", "NVIDIA Tesla T4 GPU (16 GB GDDR6 VRAM, CUDA AMP)"],
            ["Memory (RAM)", "Minimum 8 GB RAM (4 GB sufficient for Flask runtime)", "12.7 GB System RAM + 16 GB GPU VRAM"],
            ["Storage", "Minimum 15 GB free space (6.41 GB raw + 0.71 GB cleaned dataset + code)", "Google Drive persistent storage + /content/ local SSD"],
            ["Network", "Broadband internet for Colab dataset upload & package installation", "High-speed Google Cloud Drive/SSD fabric"],
        ],
        col_widths=[1.45, 2.55, 2.55],
        caption="Table 1.4: Hardware Specifications for Development, Inference, and Fine-Tuning",
    )

    add_h3(doc, "1.7.2 Software Specification")
    add_styled_table(
        doc,
        ["Software / Component", "Specification & Role in PlantGuard AI"],
        [
            ["Operating System", "Windows 10/11 (local development & verification); Ubuntu Linux (Google Colab GPU runtime). Cross-platform browser access for end users."],
            ["Python Runtime", "Python 3.10+ (verified locally on Python 3.14.7 and Colab Python 3.10+/3.11+)."],
            ["Deep Learning Stack", "PyTorch (v2.x) & Torchvision (torchvision.models.efficientnet_b0), CUDA Automatic Mixed Precision (AMP) during fine-tuning."],
            ["Web Framework", "Flask (>=3.0.0) and Werkzeug (>=3.0.0) for WSGI HTTP routing, multipart upload parsing, and static file delivery."],
            ["Image & Scientific Stack", "Pillow (PIL + ImageOps) for EXIF-safe decoding, NumPy, scikit-learn (Macro F1 & confusion matrices), Pandas, Matplotlib, and OpenCV (offline quality auditing)."],
            ["Frontend & Browsers", "HTML5, Vanilla CSS3, ES6+ JavaScript, Font Awesome 6.5, Google Fonts (Inter); compatible with Chrome, Edge, Firefox, and mobile browsers."],
        ],
        col_widths=[1.85, 4.70],
        caption="Table 1.5: Software Specifications for PlantGuard AI",
    )

    add_h2(doc, "1.8 Tools and Technologies Used")
    add_styled_table(
        doc,
        ["Layer", "Technologies & Libraries"],
        [
            ["Frontend", "HTML5, Vanilla CSS3 (Glassmorphism Design System), Vanilla JavaScript (ES6+, Fetch API, FileReader API), Font Awesome 6.5, Google Fonts (Inter)"],
            ["Backend & API", "Python 3, Flask, Werkzeug (secure_filename), Python smtplib (MIME HTML/Text email dispatch), Vercel WSGI entry point (api/index.py)"],
            ["AI & Computer Vision", "PyTorch, Torchvision, EfficientNet-B0 (1280 -> 71 head), Pillow (PIL / ImageOps), NumPy, scikit-learn, Pandas, OpenCV (dataset auditing)"],
            ["Training & Audit Tooling", "Google Colab (NVIDIA Tesla T4 GPU), ClassBalancedEpochSampler, SHA-256 & perceptual hashing (dHash/pHash/NCC), Matplotlib"],
            ["Development Tools", "Visual Studio Code, Git-compatible project layout, Chrome Developer Tools, python-docx (automated documentation generation)"],
        ],
        col_widths=[1.65, 4.90],
        caption="Table 1.6: Summary of Tools and Technologies Used",
    )

    add_h2(doc, "1.9 Comparative Review of Existing Diagnostic Approaches")
    add_para(
        doc,
        "Automated plant pathology has progressed from manual field inspection and laboratory microscopy through "
        "classical color-histogram classifiers toward modern convolutional neural networks (CNNs). Reviewing prior "
        "approaches clarifies why PlantGuard AI pairs a compound-scaled EfficientNet-B0 backbone with leak-free "
        "multi-crop curation and a zero-login web architecture."
    )
    add_para(
        doc,
        "Early agricultural vision prototypes relied on handcrafted texture descriptors (GLCM, HOG, color thresholding) "
        "fed into Support Vector Machines or Random Forests; while interpretable, handcrafted pipelines degrade "
        "sharply under outdoor shadow variations, leaf rotation, and multi-crop scale. Subsequent deep learning "
        "systems adopted VGG-16 or ResNet-50 backbones achieving strong laboratory accuracy on PlantVillage subsets, "
        "yet suffered from heavy checkpoint sizes (95–528 MB), unverified duplicate leakage across splits, and narrow "
        "crop taxonomies lacking regional South Asian staples such as Sugarcane, Mango, Cotton, Rice, Jackfruit, "
        "Cauliflower, and Pumpkin. Table 1.7 contrasts these methodologies directly against PlantGuard AI."
    )
    add_styled_table(
        doc,
        ["Diagnostic Approach", "Crop & Class Coverage", "Turnaround & Access", "Model Footprint & Rigor", "Primary Limitation vs. PlantGuard AI"],
        [
            ["Manual Visual Scouting", "Depends on local grower experience", "Immediate in field", "No automated audit", "High misdiagnosis rate across visually overlapping blights, spots, and mildews."],
            ["District Plant Pathology Lab", "Broad pathogen spectrum", "2–7 days sample transit", "Microscopy / culture", "Slow turnaround and travel cost prevent timely intervention for smallholders."],
            ["Classical CV (Color/HOG + SVM)", "Typically 1–3 crops (<10 classes)", "Fast CPU execution", "Lightweight features", "Fragile under lighting shifts, camera rotation, and complex natural backgrounds."],
            ["Heavyweight CNNs (VGG16 / ResNet50)", "Often 14–38 lab-only classes", "Requires GPU or heavy host", "95–528 MB weights", "Excessive memory footprint; many academic studies omit cross-split leakage audits."],
            ["**PlantGuard AI (EfficientNet-B0)**", "**20 Crops, 71 Classes (incl. regional crops + Unknown)**", "**< 1 sec via any browser (zero login)**", "**16.70 MB | 6-Phase Leak-Free Audit | 96.96% Test Acc**", "**Residual intra-crop Pumpkin/Rice overlap disclosed transparently via Top-3 ranking.**"],
        ],
        col_widths=[1.30, 1.25, 1.05, 1.35, 1.60],
        caption="Table 1.7: Comparative Evaluation of Plant Disease Diagnostic Approaches",
    )


# ==============================================================================
# CHAPTER 2: FIRST DELIVERABLE — PLANNING & FEASIBILITY
# ==============================================================================
def build_chapter_2(doc, diag_dir):
    add_chapter(doc, "Chapter 2: First Deliverable — Planning & Feasibility")

    add_h2(doc, "2.1 Project/Product Feasibility Report")
    add_para(
        doc,
        "Deliverable 1 evaluates whether PlantGuard AI is viable across technical, operational, economic, schedule, "
        "specification, informational, motivational, and legal-ethical dimensions before full-scale implementation. "
        "It further establishes scope boundaries, quantitative software cost estimates (Function Point Analysis, "
        "COCOMO '81, and Activity-Based Costing), task dependencies, and Critical Path Method (CPM) scheduling."
    )

    add_h3(doc, "2.1.1 Technical Feasibility")
    add_styled_table(
        doc,
        ["Technical Aspect", "Feasibility Assessment for PlantGuard AI"],
        [
            ["Deep Learning Architecture", "PyTorch and Torchvision provide mature, open-source EfficientNet-B0 support (4,098,499 parameters, 16.70 MB checkpoint), delivering high multi-class accuracy while remaining lightweight enough for CPU inference on standard laptops."],
            ["Dataset Availability & Hygiene", "Curated 28,315 raw images across 71 classes (20 crop species + Unknown Disease) were audited through Phases 0–6 into a clean, leak-free 26,494-image dataset (711.23 MB: 19,248 train, 3,627 val, 3,619 test) with zero corrupted files and zero cross-split source-family overlap."],
            ["Class Balancing & GPU Training", "Deterministic ClassBalancedEpochSampler (K=280, 19,880 samples/epoch) prevents majority-class bias without physical disk duplication, while Google Colab's free Tesla T4 GPU finishes 10 full fine-tuning epochs in 627.3 seconds (~10.5 minutes)."],
            ["Web Application Stack", "Flask + Vanilla HTML5/CSS3/JS eliminates heavy frontend build toolchains and external database bottlenecks, allowing zero-friction local execution via backend/run.py or cloud WSGI hosting."],
            ["Team Technical Readiness", "The project team possesses hands-on proficiency in Python, PyTorch, computer vision preprocessing, Flask REST APIs, and responsive frontend engineering."],
        ],
        col_widths=[1.75, 4.80],
        caption="Table 2.1: Technical Feasibility Matrix — PlantGuard AI",
    )
    add_para(doc, "PlantGuard AI is technically feasible using freely available open-source frameworks and verified datasets.", bold_prefix="Conclusion: ")

    add_h3(doc, "2.1.2 Operational Feasibility")
    add_para(
        doc,
        "Plant disease misdiagnosis imposes recurring crop losses and excessive chemical expenditure on farmers who "
        "lack rapid access to agricultural extension officers. PlantGuard AI directly resolves this operational "
        "gap through a single-screen drag-and-drop interface requiring zero technical expertise. Users upload a leaf "
        "photo from any smartphone or desktop browser and receive an immediate crop name, disease label, health "
        "status badge, confidence bar, top-3 ranked alternatives, and practical treatment advice. Because inference "
        "runs cleanly on standard CPUs without mandatory user login or complex setup, adoption barriers for farmers, "
        "agronomy students, and field extension teams remain minimal."
    )

    add_h3(doc, "2.1.3 Economic Feasibility")
    add_styled_table(
        doc,
        ["Cost Item (One-Time Development)", "Estimated Cost (PKR)", "Notes"],
        [
            ["Python 3, Flask, Werkzeug, PyTorch, Torchvision, Pillow", "0", "Open-source (BSD / MIT / Apache 2.0)"],
            ["Public Multi-Crop Leaf Image Datasets", "0", "Open academic/research agricultural datasets"],
            ["Google Colab GPU Fine-Tuning (Tesla T4)", "0", "Completed 10 epochs in 10.5 min on free tier"],
            ["Development Hardware (Personal Laptops)", "0", "Team-owned machines"],
            ["Internet, Electricity, Thesis Printing & Binding", "6,500", "Estimated direct student out-of-pocket expense"],
            ["**TOTAL DIRECT ONE-TIME COST**", "**PKR 6,500**", "Highly cost-effective academic project"],
        ],
        col_widths=[2.75, 1.45, 2.35],
        caption="Table 2.2: One-Time Development & Acquisition Cost Estimate",
        center_cols=[1],
    )
    add_styled_table(
        doc,
        ["Ongoing Operational Cost Item (Optional Production)", "Estimated Cost (PKR)", "Notes"],
        [
            ["Cloud VPS / Container Hosting (if scaled beyond localhost)", "2,000 – 4,500 / month", "PyTorch CPU container (~2 GB RAM)"],
            ["Custom Domain Name (optional)", "2,500 / year", "Standard .com / .pk domain registration"],
            ["SMTP Relay Service (optional for high-volume contact)", "0", "Free tier / standard Gmail SMTP app password"],
        ],
        col_widths=[2.75, 1.60, 2.20],
        caption="Table 2.3: Optional Ongoing Operational Cost Estimate",
        center_cols=[1],
    )
    add_bullets(doc, [
        ("Tangible Benefits: ", "Reduces diagnostic turnaround from days to under one second, curtails unnecessary fungicide/pesticide waste, and prevents avoidable harvest losses."),
        ("Intangible Benefits: ", "Promotes sustainable precision agriculture, raises farmer awareness of 70 specific crop pathologies across 20 crops, and strengthens the team's applied AI engineering portfolio."),
    ])

    add_h3(doc, "2.1.4 Schedule Feasibility")
    add_para(
        doc,
        "The project is scheduled across two academic semesters totaling exactly 32 weeks, broken into four "
        "structured phases that align verbatim with the Gantt chart (Figure 1.2) and CPM analysis (Section 2.5)."
    )
    add_styled_table(
        doc,
        ["Phase", "Major Activities", "Timeline (Weeks)"],
        [
            ["Phase 1: Planning & Acquisition", "Requirements gathering, feasibility analysis, and raw multi-crop dataset collection (Tasks A, B)", "Weeks 1 – 6"],
            ["Phase 2: Cleaning & Design", "Six-phase dataset audit & leakage removal, architecture & UI/UX wireframing (Tasks C, D)", "Weeks 7 – 12"],
            ["Phase 3: Modeling & Web Dev", "EfficientNet-B0 Colab fine-tuning, evaluation, Flask REST API & SPA frontend (Tasks E, F, G)", "Weeks 13 – 22"],
            ["Phase 4: Integration & Testing", "Model-backend integration, preprocessing alignment, IEEE 829 testing, documentation & defense (Tasks H, I, J)", "Weeks 23 – 32"],
        ],
        col_widths=[1.85, 3.40, 1.30],
        caption="Table 2.4: Four-Phase Schedule Feasibility Plan (32 Weeks Total)",
        center_cols=[2],
    )

    add_h3(doc, "2.1.5 Specification Feasibility")
    add_para(
        doc,
        "All functional and non-functional requirements of PlantGuard AI are well-defined, unambiguous, and directly "
        "grounded in the implemented Flask endpoints and PyTorch engine:"
    )
    add_bullets(doc, [
        ("Core Functional Capabilities: ", "Multi-format leaf upload (JPG, JPEG, PNG, WEBP, BMP up to 16 MB), client-side preview, EXIF-corrected 224x224 tensor preprocessing, 71-class EfficientNet-B0 inference, confidence score and top-3 display, balanced nested-parenthesis crop/disease parsing, tailored treatment guidance, in-memory session history (/api/history) and statistics (/api/stats), interactive 5-stage workflow demo, FAQ, and SMTP contact form (/api/contact)."),
        ("Non-Functional Guarantees: ", "Lazy singleton model loading (loaded once per process for low latency), stateless temporary file handling without permanent PII database storage, strict extension/size sanitization, responsive mobile/desktop layout, and verified CPU/CUDA compatibility."),
    ])

    add_h3(doc, "2.1.6 Information Feasibility")
    add_para(
        doc,
        "Abundant peer-reviewed literature, official software documentation, and verified datasets support every "
        "stage of PlantGuard AI: public agricultural repositories (PlantVillage and multi-crop Kaggle field collections "
        "for Mango, Rice, Sugarcane, Cotton, Jackfruit, Pumpkin, and Cauliflower), the original EfficientNet compound "
        "scaling paper (Tan & Le, 2019), official PyTorch/Torchvision and Flask documentation, and IEEE Std 829-1998 "
        "software test documentation guidelines."
    )

    add_h3(doc, "2.1.7 Motivational Feasibility")
    add_para(
        doc,
        "Agriculture forms the backbone of Pakistan's rural economy—especially in fertile districts such as Sargodha "
        "known for citrus, sugarcane, rice, wheat, and orchards. Building a genuine, evidence-verified AI diagnostic "
        "tool tailored to locally relevant crops (Mango, Citrus/Orange, Sugarcane, Rice, Cotton, Potato, Tomato, "
        "Pumpkin) provides strong social impact, academic rigor, and practical career motivation for the development team."
    )

    add_h3(doc, "2.1.8 Legal & Ethical Feasibility")
    add_styled_table(
        doc,
        ["Legal / Ethical Dimension", "Compliance Assessment"],
        [
            ["Open-Source Licensing", "PyTorch (BSD-3), Flask (BSD-3), Pillow (HPND), scikit-learn (BSD-3), and Font Awesome Free are used strictly in compliance with their open-source licenses for academic work."],
            ["Dataset Provenance", "All 26,494 cleaned leaf images originate from publicly released academic/research agricultural datasets; no proprietary commercial imagery was appropriated."],
            ["User Privacy & Data Minimization", "The application collects no user accounts, passwords, or biometric data. Uploaded leaf photos are processed solely for diagnosis; contact form submissions are used strictly to deliver inquiries."],
            ["Responsible AI Transparency", "PlantGuard AI explicitly discloses known limitations (intra-crop Pumpkin/Rice ambiguity, absence of a secondary Unknown Disease confidence cutoff, and advisory—not prescriptive—treatment text requiring agronomist confirmation before chemical application)."],
        ],
        col_widths=[1.85, 4.70],
        caption="Table 2.5: Legal and Ethical Feasibility Assessment",
    )

    add_h3(doc, "2.1.9 Project Risk Register & Mitigation Strategy")
    add_para(
        doc,
        "Proactive risk management guided engineering decisions throughout all four project phases. Table 2.6 "
        "catalogs the primary technical, data-hygiene, operational, and schedule risks identified during planning "
        "alongside the concrete mitigations implemented and verified in PlantGuard AI."
    )
    add_styled_table(
        doc,
        ["Risk ID", "Risk Description", "Category", "Impact", "Implemented Mitigation & Outcome"],
        [
            ["RSK-01", "Pre-split perceptual/augmentation duplicate leakage inflating validation metrics", "Data Integrity", "Critical", "Executed 6-phase audit with 8-way dihedral pHash clustering (24,243 families); enforced zero cross-split family overlap."],
            ["RSK-02", "Minority-class bias across uneven crop counts (187 to 346 training images)", "Model Fairness", "High", "Built deterministic ClassBalancedEpochSampler (K=280, 19,880 samples/epoch) with <=1 cumulative exposure delta and zero disk bloat."],
            ["RSK-03", "Training-vs-serving preprocessing drift (Resize(256)/CenterCrop vs. Resize(224))", "Integration", "High", "Audited and aligned backend/model_engine.py with ImageOps.exif_transpose() + Resize((224,224)); verified exact parity (PG-TIR-001)."],
            ["RSK-04", "Corrupted, oversized (>16 MB), or non-image file uploads crashing Flask server", "Security / Ops", "High", "Enforced MAX_CONTENT_LENGTH=16 MB, allowed_file() extension/MIME gate, Werkzeug secure_filename, and HTTP 400 error traps."],
            ["RSK-05", "Local disk exhaustion during dataset cleaning (6.412 GB raw dataset on C: drive)", "Infrastructure", "Medium", "Enforced strict 6.5 GB free-space gate and standardized clean RGB JPEGs to <=512 px, shrinking footprint by 89.2% to 711.23 MB."],
            ["RSK-06", "Google Colab GPU session timeouts interrupting multi-epoch fine-tuning", "Schedule / ML", "Medium", "Implemented atomic epoch checkpointing to Google Drive and CUDA AMP mixed precision, finishing 10 epochs in 627.3 s (~10.5 min)."],
            ["RSK-07", "Intra-crop symptom overlap among visually similar Pumpkin and Rice pathologies", "Domain ML", "Medium", "Reported exact weakest-10 test F1 metrics honestly and exposed Top-3 softmax probabilities in the UI for agronomist cross-checking."],
        ],
        col_widths=[0.62, 1.85, 0.90, 0.65, 2.53],
        caption="Table 2.6: Project Risk Register and Implemented Mitigation Matrix",
        center_cols=[0, 3],
    )

    # ------------------------------------------------------------------
    # 2.2 SCOPE
    # ------------------------------------------------------------------
    add_h2(doc, "2.2 Project/Product Scope")
    add_para(
        doc,
        "PlantGuard AI focuses sharply on static digital leaf photograph diagnosis across 71 trained categories "
        "(20 crop species + Unknown Disease) via a lightweight web interface."
    )
    add_bullets(doc, [
        ("Inside Scope: ", "Single-leaf static image upload (JPG, JPEG, PNG, WEBP, BMP <= 16 MB); automated EXIF orientation correction, RGB conversion, and 224x224 ImageNet tensor normalization; PyTorch EfficientNet-B0 71-class inference; top-3 confidence ranking; balanced nested-parenthesis label parsing; rule-based healthy/infected treatment guidance; in-memory session history and scan statistics; interactive workflow demonstration; and SMTP-backed contact inquiry dispatch."),
        ("Outside Scope: ", "Real-time drone/live-video streaming analysis, multi-leaf object-detection bounding-box counting within whole-field panoramas, native iOS/Android mobile binaries, permanent cloud user accounts/SQL databases, automated soil/weather IoT telemetry, and certified veterinary or human medical diagnostics."),
        ("Scope Management: ", "Every candidate enhancement was evaluated against diagnostic accuracy and semester timeline constraints. Excluding permanent user-account databases and live video pipelines allowed the team to invest deeply in a six-phase dataset leakage audit and GPU fine-tuning—lifting test accuracy to 96.96%."),
    ])

    # ------------------------------------------------------------------
    # 2.3 PROJECT/PRODUCT COSTING (100% Python-Verified Math)
    # ------------------------------------------------------------------
    add_h2(doc, "2.3 Project/Product Costing")
    add_h3(doc, "2.3.1 Project Cost Estimation by Function Point Analysis (FPA)")
    add_para(
        doc,
        "Function Point Analysis estimates functional software size independently of programming language by weighting "
        "external inputs (EI), external outputs (EO), external inquiries (EQ), internal logical files (ILF), and "
        "external interface files (EIF), then adjusting by the 14 General System Characteristics (GSCs)."
    )

    fpa_items = [
        ("Leaf Image Upload Input (POST /api/predict)", "User Input (EI)", 1, "Complex", 6),
        ("Contact Inquiry Form Input (POST /api/contact)", "User Input (EI)", 1, "Average", 4),
        ("Diagnosis, Status & Treatment Output", "User Output (EO)", 1, "Complex", 7),
        ("Confidence Bar & Top-3 Probabilistic Ranking", "User Output (EO)", 1, "Average", 5),
        ("Stats & Session History Queries (GET/DELETE)", "User Inquiry (EQ)", 3, "Simple", 3),
        ("Cleaned Multi-Crop Dataset & Lineage Manifests", "Internal File (ILF)", 1, "Complex", 15),
        ("EfficientNet-B0 Weights & 71-Class Taxonomy", "Internal File (ILF)", 1, "Complex", 15),
        ("External Dataset Repos & SMTP Mail Interface", "External Interface (EIF)", 1, "Simple", 5),
    ]
    fpa_rows = []
    ufp_total = 0
    for comp, ctype, cnt, cpx, wt in fpa_items:
        tot = cnt * wt
        ufp_total += tot
        fpa_rows.append([comp, ctype, str(cnt), cpx, str(wt), str(tot)])
    assert ufp_total == 66
    fpa_rows.append(["**TOTAL UNADJUSTED FUNCTION POINTS (UFP)**", "", "", "", "", f"**{ufp_total}**"])

    add_styled_table(
        doc,
        ["Component", "Type", "Count", "Complexity", "Weight", "Total FP"],
        fpa_rows,
        col_widths=[2.35, 1.30, 0.55, 0.85, 0.65, 0.85],
        caption="Table 2.7: Unadjusted Function Point (UFP) Count Summary — PlantGuard AI",
        center_cols=[2, 3, 4, 5],
        font_size=8.6,
    )

    gscs = [
        (1, "Data Communications", 3), (2, "Distributed Data Processing", 1),
        (3, "Performance", 4), (4, "Heavily Used Configuration", 2),
        (5, "Transaction Rate", 3), (6, "On-Line Data Entry", 4),
        (7, "End-User Efficiency", 5), (8, "On-Line Update", 2),
        (9, "Complex Processing (71-Class CNN + EXIF)", 5), (10, "Reusability", 3),
        (11, "Installation Ease", 4), (12, "Operational Ease", 4),
        (13, "Multiple Sites", 2), (14, "Facilitate Change", 3),
    ]
    sum_fi = sum(x[2] for x in gscs)
    assert sum_fi == 45
    vaf = 0.65 + 0.01 * sum_fi
    fp_adj = round(ufp_total * vaf, 2)
    labor_rate = 50000
    prod_fp_pm = 8
    cost_per_fp = labor_rate / prod_fp_pm
    effort_pm_fp = fp_adj / prod_fp_pm
    total_cost_fp = fp_adj * cost_per_fp

    gsc_rows = []
    for i in range(7):
        l = gscs[i]
        r = gscs[i + 7]
        gsc_rows.append([str(l[0]), l[1], str(l[2]), str(r[0]), r[1], str(r[2])])
    gsc_rows.append(["", "**Total ΣFi (Sum of 14 GSC Ratings)**", "", "", "", f"**{sum_fi}**"])

    add_styled_table(
        doc,
        ["#", "Characteristic", "Rating", "#", "Characteristic", "Rating"],
        gsc_rows,
        col_widths=[0.35, 2.35, 0.55, 0.35, 2.40, 0.55],
        caption="Table 2.8: Value Adjustment Factor (VAF) — 14 General System Characteristics (Scale 0–5)",
        center_cols=[0, 2, 3, 5],
        font_size=8.6,
    )

    add_callout(
        doc,
        "Function Point Analysis Calculation (Verified)",
        f"VAF = 0.65 + 0.01 x ΣFi = 0.65 + 0.01 x {sum_fi} = {vaf:.2f}\n"
        f"Adjusted Function Points (FP) = UFP x VAF = {ufp_total} x {vaf:.2f} = {fp_adj:.2f} FP\n"
        f"Assumptions: Commercial Equivalent Labor Rate = PKR {labor_rate:,}/month | Productivity = {prod_fp_pm} FP/person-month\n"
        f"Cost per Function Point = PKR {labor_rate:,} / {prod_fp_pm} = PKR {cost_per_fp:,.0f}\n"
        f"Estimated Effort = {fp_adj:.2f} / {prod_fp_pm} = {effort_pm_fp:.2f} person-months\n"
        f"Equivalent Commercial Project Cost = {fp_adj:.2f} x PKR {cost_per_fp:,.0f} = PKR {total_cost_fp:,.0f}"
    )

    add_h3(doc, "2.3.2 Project Cost Estimation by COCOMO '81")
    kloc = 4.5
    pm_basic = 3.0 * (kloc ** 1.12)
    td_basic = 2.5 * (pm_basic ** 0.35)
    team_basic = pm_basic / td_basic
    eaf = 0.85
    pm_inter = pm_basic * eaf
    cost_inter = pm_inter * labor_rate

    add_para(
        doc,
        "Under the Constructive Cost Model (COCOMO '81), PlantGuard AI is classified as a Semi-Detached software "
        "project (coefficients a = 3.0, b = 1.12, c = 2.5, d = 0.35) because it combines standard web engineering "
        "with specialized deep learning preprocessing, deterministic balanced sampling, and PyTorch neural inference. "
        "The verified delivered codebase across Flask backend, SPA frontend, evaluation scripts, and Colab training "
        f"pipelines totals approximately {kloc:.1f} KLOC (4,500 lines of code)."
    )
    add_callout(
        doc,
        "COCOMO '81 Basic & Intermediate Calculations (Semi-Detached Mode, KLOC = 4.5)",
        f"Basic COCOMO Effort (PM)   = 3.0 x ({kloc:.1f})^1.12 = 3.0 x {kloc**1.12:.4f} = {pm_basic:.2f} person-months\n"
        f"Development Time (TD)      = 2.5 x ({pm_basic:.2f})^0.35 = 2.5 x {pm_basic**0.35:.4f} = {td_basic:.2f} months\n"
        f"Recommended Team Size      = {pm_basic:.2f} / {td_basic:.2f} = {team_basic:.2f} persons (~3 FYP members)\n"
        f"Intermediate EAF (M)       = {eaf:.2f} (reflecting pretrained Torchvision weights, Flask, and Colab T4 GPU acceleration)\n"
        f"Intermediate Effort (PM)   = {pm_basic:.2f} x {eaf:.2f} = {pm_inter:.2f} person-months\n"
        f"Equivalent Commercial Cost = {pm_inter:.2f} x PKR {labor_rate:,} = PKR {cost_inter:,.0f}"
    )

    add_h3(doc, "2.3.3 Activity-Based Costing (ABC) — Dataset Audit & Model Accuracy Analysis")
    add_para(
        doc,
        "Activity-Based Costing breaks PlantGuard AI into its five core engineering workstreams, detailing the "
        "actual dataset curation, six-phase quality audit, EfficientNet-B0 training/fine-tuning metrics, and "
        "independent test-set accuracy achieved across all 71 plant disease classes."
    )

    # ---- ACTIVITY 1: DATASET COLLECTION, PREPROCESSING & QUALITY AUDIT ----
    p_a1 = add_para(doc, "", bold_prefix="1. Dataset Collection, Preprocessing & Six-Phase Quality Audit", space_after=4)
    p_a1.paragraph_format.keep_with_next = True
    add_para(
        doc,
        "The PlantGuard AI dataset was compiled from public multi-crop agricultural imagery covering 20 distinct "
        "crop species (Apple, Blueberry, Cauliflower, Cherry (including sour), Corn (maize), Cotton, Grape, "
        "Jackfruit, Mango, Orange, Peach, Pepper bell, Potato, Pumpkin, Raspberry, Rice, Soybean, Strawberry, "
        "Sugarcane, and Tomato) across 70 healthy/diseased categories plus 1 closed-set Unknown Disease class "
        "(index 57), totaling 71 classes. Starting from 28,500 raw images, 185 exact byte duplicates were first "
        "isolated into dataset_duplicates_backup/, establishing the immutable Phase 0 baseline of 28,315 images "
        "(6.412 GB) inside backend/dataset/."
    )
    add_para(
        doc,
        "A comprehensive six-phase read-only audit (Phases 0–6) uncovered severe pre-split augmentation leakage "
        "(701 train->val, 657 train->test, and 203 val->test perceptual/flipped sibling pairs), 3,321 EXIF "
        "orientation anomalies, 508 trailing MPO metadata payloads, 1 palette-mode PNG, >6,362 oversized images "
        "(up to 6000x5999 px), 739 grayscale/streaked Sugarcane images, 40 extreme white-out overexposed images, "
        "1 empty lab table image, and 1 contradictory Pumpkin duplicate pair. Using anchor-verified bounded-diameter "
        "clustering (24,243 unique source-leaf families; 441 false-positive edges rejected) and deterministic "
        "stratified group splitting (seed 42), the clean leak-free dataset was built separately under "
        "backend/dataset_processed/ with all 26,494 images standardized to upright 3-channel RGB JPEGs (<=512 px, "
        "aspect ratio preserved), shrinking disk footprint by 89.2% to 711.23 MB while keeping backend/dataset/ "
        "100% untouched."
    )
    add_styled_table(
        doc,
        ["Audit Phase", "Objective", "Verified Measurements & Decisions"],
        [
            ["Pre-Phase 0", "Initial duplicate isolation (28,500 raw)", "Moved 185 exact byte-identical duplicates to dataset_duplicates_backup/, establishing 28,315 active images."],
            ["Phase 0 (Safety)", "Freeze immutable baseline & SHA-256 hashes", "Logged 28,315 files (6.412 GB) in baseline_backup/dataset_baseline_manifest.json plus 4 protected code/model SHA-256 digests."],
            ["Phase 1 (Structure)", "Inspect 71 classes, sizes & file formats", "Verified 71/71 classes across 20 crops + Unknown Disease; flagged >6,362 images >512 px (up to 6000x5999), 1 P-mode PNG, 508 MPO trailers, and 3,321 EXIF anomalies."],
            ["Phase 2 (Image QA)", "Detect exposure, blur, grayscale & non-plant", "Identified 739 grayscale/streaked Sugarcane images, 40 extreme white-out overexposed frames, 1 empty Soybean lab table, and retained valid blue-sheet Mango cutouts."],
            ["Phase 3 (Leakage)", "SHA-256, dHash & 8-way dihedral pHash", "Uncovered severe cross-split leakage: 701 train->val, 657 train->test, and 203 val->test sibling pairs plus 1 contradictory Pumpkin duplicate pair."],
            ["Phase 4 (Strategy)", "Bounded-diameter clustering & split plan", "Grouped images into 24,243 verified source-leaf families (rejecting 441 false-positive edges) and designed deterministic stratified group splits (seed 42)."],
            ["Phase 5 (Cleaning)", "Build separate backend/dataset_processed/", "Standardized 26,494 upright 3-channel RGB JPEGs <=512 px (711.23 MB, -89.2% size); quarantined 782 Manual Review Queue files; removed 1,038 redundant eval siblings + 1 post-norm train dup."],
            ["Phase 6 (Verify)", "Independent decode, leakage & sampler QA", "Confirmed 0 corrupted files, 0 non-RGB images, 0 EXIF!=1, 0 exact/perceptual cross-split leakage, 71/71 label parity, and 10-epoch K=280 sampler dry-run PASS."],
        ],
        col_widths=[1.15, 1.75, 3.65],
        caption="Table 2.9: Six-Phase Dataset Quality & Leakage Audit Progression (Phases 0–6)",
    )
    add_styled_table(
        doc,
        ["Dataset Split", "Image Count", "Share (%)", "Classes", "Min / Max / Mean per Class", "Status"],
        [
            ["Training (train/)", "19,248", "72.65%", "71 / 71", "187 / 346 / 271.10", "Balanced via K=280 Sampler"],
            ["Validation (val/)", "3,627", "13.69%", "71 / 71", "26 / 74 / 51.08", "Untouched (Model Selection)"],
            ["Testing (test/)", "3,619", "13.66%", "71 / 71", "26 / 74 / 50.97", "Untouched (Final Eval Only)"],
            ["**TOTAL CLEANED DATASET**", "**26,494**", "**100.00%**", "**71 / 71**", "**261 / 494 / 373.15**", "**711.23 MB | Zero Leakage**"],
        ],
        col_widths=[1.45, 0.85, 0.72, 0.65, 1.38, 1.50],
        caption="Table 2.10: Final Cleaned & Leak-Free PlantGuard AI Dataset Split Overview (backend/dataset_processed/)",
        center_cols=[1, 2, 3],
    )
    add_styled_table(
        doc,
        ["Dataset Audit & Integrity Metric", "Before Cleaning (backend/dataset/)", "After Cleaning (backend/dataset_processed/)", "Result"],
        [
            ["Total Accounted Images", "28,315 (Phase 0 baseline)", "26,494 cleaned + 782 MRQ + 1,038 eval-red. + 1 dup = 28,315", "PASS"],
            ["Disk Footprint", "6,565.72 MB (6.412 GB)", "711.23 MB (0.695 GB) — 89.2% reduction", "PASS"],
            ["Corrupted / Zero-Byte / Non-RGB", "0 / 0 / 1 (P-mode PNG)", "0 / 0 / 0 (100% 3-channel RGB JPEG)", "PASS"],
            ["Oversized (>512 px) / EXIF!=1 / MPO", ">6,362 / 3,321 / 508", "0 / 0 / 0 (0 PIL warnings)", "PASS"],
            ["Exact SHA-256 Duplicates", "0 (185 moved pre-Phase 0)", "0 within-split / 0 cross-split", "PASS"],
            ["Cross-Split Perceptual/Aug Leakage", "701 T->V / 657 T->Te / 203 V->Te", "0 T->V / 0 T->Te / 0 V->Te (0 family_id overlap)", "PASS"],
            ["Manual Review Queue (Quarantined)", "0 (mixed into splits)", "782 intact files (739 Sugarcane B&W, 40 white-out, 2 Pumpkin conflict, 1 empty table)", "PASS"],
        ],
        col_widths=[1.90, 1.55, 2.45, 0.65],
        caption="Table 2.11: Before-and-After Dataset Quality & Leakage Verification",
        center_cols=[3],
    )

    # Dynamically read-only inspect the canonical 71-class distribution from backend/dataset_processed/
    proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proc_root = os.path.join(proj_root, "backend", "dataset_processed")
    cls_json = os.path.join(proj_root, "backend", "models", "class_names.json")
    with open(cls_json, "r", encoding="utf-8") as fh:
        all_71 = json.load(fh)
    dist_rows = []
    tot_tr = tot_va = tot_te = 0
    for idx, cname in enumerate(all_71):
        tr_c = len(os.listdir(os.path.join(proc_root, "train", cname)))
        va_c = len(os.listdir(os.path.join(proc_root, "val", cname)))
        te_c = len(os.listdir(os.path.join(proc_root, "test", cname)))
        tot_tr += tr_c
        tot_va += va_c
        tot_te += te_c
        bucket = "Minority (<280)" if tr_c < 280 else ("Exact (280)" if tr_c == 280 else "Majority (>280)")
        dist_rows.append([str(idx), cname, str(tr_c), str(va_c), str(te_c), str(tr_c + va_c + te_c), bucket])
    dist_rows.append(["**ALL**", "**71 Verified Classes (100% Leak-Free)**", f"**{tot_tr:,}**", f"**{tot_va:,}**", f"**{tot_te:,}**", f"**{tot_tr + tot_va + tot_te:,}**", "**K=280/Ep**"])

    add_para(
        doc,
        "For full scientific reproducibility, Table 2.12 enumerates the verified per-class image counts across all "
        "71 classes inside backend/dataset_processed/ alongside each class's ClassBalancedEpochSampler allocation "
        "bucket (41 minority classes below K=280, 14 exact classes at K=280, and 16 majority classes above K=280)."
    )
    add_styled_table(
        doc,
        ["Idx", "Canonical Class Name (class_names.json)", "Train", "Val", "Test", "Total", "Sampler Bucket"],
        dist_rows,
        col_widths=[0.42, 2.55, 0.56, 0.48, 0.48, 0.58, 1.48],
        caption="Table 2.12: Complete 71-Class Cleaned Dataset Distribution and Sampler Allocation (26,494 Images)",
        center_cols=[0, 2, 3, 4, 5],
    )
    add_para(
        doc,
        "To eliminate class imbalance during training without physically duplicating files on disk, a deterministic "
        "ClassBalancedEpochSampler (K = 280 samples per class per epoch -> 71 x 280 = 19,880 effective training "
        "samples/epoch, seed 42 + epoch) was implemented across the 41 minority classes (<280, smallest: Yellow "
        "(Sugarcane) with 187 images), 14 exact classes (==280), and 16 majority classes (>280, largest: Unknown "
        "Disease with 346 images). Within each epoch, minority images appear strictly 1–2x with fresh on-the-fly "
        "augmentation (Resize((224,224)), RandomHorizontalFlip(0.5), RandomRotation(15), ColorJitter(0.15, 0.15, "
        "0.15), ImageNet normalization) and cumulative exposure across epochs differs by at most +/- 1. Validation "
        "and test splits receive only deterministic Resize((224,224)) + ImageNet normalization."
    )

    # ---- ACTIVITY 2: MODEL ARCHITECTURE, TRAINING, FINE-TUNING & ACCURACY ----
    p_a2 = add_para(doc, "", bold_prefix="2. Model Architecture, Training, Fine-Tuning & Accuracy Evaluation", space_after=4)
    p_a2.paragraph_format.keep_with_next = True
    add_para(
        doc,
        "PlantGuard AI uses torchvision.models.efficientnet_b0 (4,098,499 parameters, 360 state-dict keys) with "
        "its classifier head configured as Linear(1280 -> 71). The original baseline checkpoint (preserved at "
        "backend/models/plantguard_efficientnet_old_backup.pth, 16,693,455 bytes, SHA-256 d8cbe02a...20013b) "
        "froze the entire convolutional backbone and trained only classifier[1] for 5 epochs on the legacy leaked "
        "dataset (Adam lr=1e-3, plain CrossEntropyLoss), yielding 86.04% accuracy (85.91% Macro F1, loss 0.4266) "
        "on the original 4,275-image validation split and 90.43% accuracy (0.9034 Macro F1, loss 0.9689 with "
        "label_smoothing=0.05) on the cleaned 3,627-image validation split."
    )
    add_para(
        doc,
        "To maximize real-world accuracy across all 71 classes, the full EfficientNet-B0 network was unfrozen and "
        "fine-tuned on Google Colab (NVIDIA Tesla T4 GPU, CUDA AMP mixed precision) for 10 epochs (total runtime "
        "627.3 seconds / ~10 min 27 sec) using AdamW (lr=1e-4, weight_decay=1e-4), CosineAnnealingLR (T_max=10, "
        "eta_min=1e-6), batch_size=32, CrossEntropyLoss(label_smoothing=0.05), and ClassBalancedEpochSampler "
        "(K=280). Best checkpoint selection was governed strictly by Validation Macro F1. Epoch 8 achieved peak "
        "validation performance (96.94% accuracy, 0.9710 Macro F1, val loss 0.5499) and was deployed as "
        "backend/models/plantguard_efficientnet.pth (16,700,341 bytes, SHA-256 0fe52773...8d00). On the completely "
        "untouched 3,619-image test split, Epoch 8 achieved 96.96% Test Accuracy, 0.9696 Test Macro F1, and 0.5525 "
        "Test Loss, with 33 of 71 classes achieving a perfect 1.0000 F1 score."
    )
    add_styled_table(
        doc,
        ["Dimension / Metric", "Old Baseline Model (Frozen Backbone)", "Fine-Tuned Model (Colab Epoch 8 — Deployed)"],
        [
            ["Model File & Size", "plantguard_efficientnet_old_backup.pth (16,693,455 B)", "plantguard_efficientnet.pth (16,700,341 B)"],
            ["SHA-256 Digest", "d8cbe02a92881cbe14f92bfc07fbdec4dc24cb2e6a66104b33b972ae2120013b", "0fe52773ec7b34472ed2afd1242dee6cf536324ffb235cdaa8ecfba068738d00"],
            ["Architecture & Head", "EfficientNet-B0 (1280 -> 71, 4,098,499 params)", "EfficientNet-B0 (1280 -> 71, 360/360 strict keys)"],
            ["Backbone & Optimizer", "Frozen backbone | Adam(lr=1e-3), no scheduler", "Full-network unfrozen | AdamW(1e-4, wd=1e-4) + CosineAnnealingLR"],
            ["Dataset & Balancing", "Uncleaned 19,950/4,275 | shuffle=True", "Cleaned 19,248/3,627/3,619 | ClassBalancedEpochSampler (K=280)"],
            ["Loss & Hardware", "Plain CrossEntropyLoss | 5 epochs", "CrossEntropyLoss(LS=0.05) | Colab Tesla T4 AMP, 10 ep (627.3 s)"],
            ["Orig Val (4,275 imgs)", "Loss 0.4266 | Acc 86.04% | Macro F1 85.91% | Conf 83.07%", "Replaced by leak-free cleaned splits"],
            ["Clean Val (3,627 imgs)", "Loss 0.9689 | Acc 90.43% | Macro F1 0.9034", "**Loss 0.5499 | Acc 96.94% | Macro F1 0.9710 (+6.76 pts F1)**"],
            ["Untouched Test (3,619)", "Not evaluated", "**Loss 0.5525 | Acc 96.96% | Macro F1 0.9696 (33/71 F1=1.00)**"],
        ],
        col_widths=[1.55, 2.45, 2.55],
        caption="Table 2.13: Old Baseline vs. Deployed Colab Fine-Tuned Epoch 8 Model Comparison",
    )
    add_styled_table(
        doc,
        ["Hyperparameter / Design Choice", "Selected Value", "Engineering Justification"],
        [
            ["Backbone Unfreezing", "Full-network fine-tuning (all 4,098,499 params)", "Baseline frozen features plateaued at 90.43% on cleaned validation; adapting intermediate MBConv filters enabled fine-grained fungal/viral texture discrimination (+6.51% accuracy)."],
            ["Optimizer & Weight Decay", "AdamW (lr = 1e-4, weight_decay = 1e-4)", "Decoupled L2 regularization prevents overfitting on 19,248 training images while preserving pretrained ImageNet/baseline representations."],
            ["Learning Rate Schedule", "CosineAnnealingLR (T_max = 10, eta_min = 1e-6)", "Smoothly decays step size from 1.00e-04 down to 2.14e-05 at Epoch 8 without abrupt validation spikes."],
            ["Loss Regularization", "CrossEntropyLoss(label_smoothing = 0.05)", "Dampens overconfident softmax logits on visually ambiguous intra-crop lesions and improves probability calibration."],
            ["Class Balancing", "ClassBalancedEpochSampler (K = 280, seed = 42 + ep)", "Guarantees 19,880 equalized samples/epoch (71 x 280) with zero physical disk duplication and <=1 cumulative exposure difference across epochs."],
            ["Mixed Precision & Batch Size", "CUDA AMP (FP16/FP32) + batch_size = 32", "Doubles throughput on Colab Tesla T4 VRAM (60–65 s/epoch; 627.3 s total) with stable BatchNorm statistics."],
            ["Selection Criterion", "Validation Macro F1 (best checkpoint = Epoch 8)", "Weights every one of the 71 disease classes equally rather than allowing larger classes to dominate checkpoint selection."],
        ],
        col_widths=[1.75, 1.75, 3.05],
        caption="Table 2.14: Fine-Tuning Hyperparameter Configuration and Engineering Justification",
    )
    add_styled_table(
        doc,
        ["Epoch", "Time", "LR", "Tr Loss", "Tr Acc", "Val Loss", "Val Acc", "Val Macro F1", "Status"],
        [
            ["0 (Base)", "—", "—", "—", "—", "0.9689", "90.43%", "0.9034", "Pre-FT Base"],
            ["1", "65.8 s", "1.00e-04", "0.8069", "90.77%", "0.6572", "95.15%", "0.9521", "BEST"],
            ["2", "60.1 s", "9.76e-05", "0.6536", "94.94%", "0.6237", "96.31%", "0.9643", "BEST"],
            ["3", "61.6 s", "9.05e-05", "0.5987", "96.53%", "0.6018", "96.08%", "0.9625", "—"],
            ["4", "62.0 s", "7.96e-05", "0.5688", "97.18%", "0.5806", "96.33%", "0.9654", "BEST"],
            ["5", "62.3 s", "6.58e-05", "0.5474", "97.60%", "0.5729", "96.61%", "0.9677", "BEST"],
            ["6", "62.7 s", "5.05e-05", "0.5322", "98.05%", "0.5667", "96.55%", "0.9668", "—"],
            ["7", "63.1 s", "3.52e-05", "0.5181", "98.48%", "0.5603", "96.86%", "0.9702", "BEST"],
            ["**8**", "**63.0 s**", "**2.14e-05**", "**0.5103**", "**98.69%**", "**0.5499**", "**96.94%**", "**0.9710**", "**SELECTED**"],
            ["9", "63.2 s", "1.05e-05", "0.5051", "98.78%", "0.5519", "96.80%", "0.9697", "—"],
            ["10", "63.5 s", "3.42e-06", "0.5004", "98.88%", "0.5512", "96.88%", "0.9705", "Final"],
            ["**Test (Ep 8)**", "**—**", "**—**", "**—**", "**—**", "**0.5525**", "**96.96%**", "**0.9696**", "**3,619 Test**"],
        ],
        col_widths=[0.74, 0.56, 0.72, 0.65, 0.68, 0.68, 0.68, 0.84, 1.00],
        caption="Table 2.15: Epoch-by-Epoch Tesla T4 Fine-Tuning & Final Test Evaluation Metrics (Total: 627.3 s)",
        highlight_rows={8: HEX_ZEBRA, 11: "E0F2FE"},
        center_cols=[0, 1, 2, 3, 4, 5, 6, 7, 8],
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_app_b_training_curves.png"),
        "Figure 2.1: Colab Tesla T4 Fine-Tuning Curves — Loss Convergence, Accuracy & Val Macro F1 (Epochs 0–10)",
        width_inches=6.45,
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_app_b_baseline_vs_finetuned.png"),
        "Figure 2.2: Baseline vs. Fine-Tuned Accuracy Progression & 10 Lowest Epoch 8 Test F1 Classes",
        width_inches=6.45,
    )
    add_styled_table(
        doc,
        ["Rank", "Lowest Test Class (3,619 Untouched Test Images)", "Precision", "Recall", "F1-Score", "Support"],
        [
            ["1", "Bacterial Leaf Spot (Pumpkin)", "0.9070", "0.6500", "0.7573", "60"],
            ["2", "Healthy (Rice)", "0.7097", "0.8148", "0.7586", "54"],
            ["3", "Hispa (Rice)", "0.8163", "0.7273", "0.7692", "55"],
            ["4", "Powdery Mildew (Pumpkin)", "0.9057", "0.8136", "0.8571", "59"],
            ["5", "Healthy Leaf (Pumpkin)", "0.7733", "0.9667", "0.8593", "60"],
            ["6", "LeafBlast (Rice)", "0.9767", "0.7778", "0.8660", "54"],
            ["7", "Healthy (Jackfruit)", "0.8387", "1.0000", "0.9123", "26"],
            ["8", "Downy Mildew (Pumpkin)", "0.8657", "0.9667", "0.9134", "60"],
            ["9", "Healthy (Sugarcane)", "0.9167", "0.9167", "0.9167", "36"],
            ["10", "Mosaic (Sugarcane)", "0.8919", "0.9429", "0.9167", "35"],
        ],
        col_widths=[0.50, 2.65, 0.88, 0.84, 0.88, 0.80],
        caption="Table 2.16: 10 Lowest Test F1 Classes — Epoch 8 Model (33 of 71 Classes Hit Perfect 1.0000 F1)",
        center_cols=[0, 2, 3, 4, 5],
    )

    # ---- ACTIVITIES 3-5 & DIRECT COST SUMMARY ----
    add_bullets(doc, [
        ("Activity 3 — Web Application Development (Flask + SPA Frontend): ", "Built backend/app.py, backend/model_engine.py, six HTML5 templates, glassmorphism CSS3, and ES6+ interactive client logic including drag-and-drop upload, animated workflow demonstration, and SMTP contact dispatch."),
        ("Activity 4 — System Integration, Defect Remediation & IEEE 829 Testing: ", "Aligned backend preprocessing with Colab Resize((224, 224)) + ImageOps.exif_transpose(), fixed nested-parenthesis label parsing across 71/71 labels, and verified 4/4 live smoke tests (Yellow (Sugarcane) 98.6%, Northern Leaf Blight (Corn (maize)) 98.6%, Powdery mildew (Cherry (including sour)) 96.8%, Algal Leaf Spot (Jackfruit) 98.2%)."),
        ("Activity 5 — Documentation & Final Viva Preparation: ", "Authored complete FYP documentation, generated high-DPI architecture/UML/DFD/training diagrams and live UI screenshots, and verified SHA-256 asset integrity."),
    ])
    add_styled_table(
        doc,
        ["Activity Workstream", "Duration", "Resources", "Direct Cost (PKR)"],
        [
            ["1. Dataset Collection, Audit & Cleaning (Phases 0–6)", "12 Weeks", "3 Members, Open-Source Python", "0"],
            ["2. EfficientNet-B0 Colab Fine-Tuning & Evaluation", "10 Weeks", "3 Members, Colab Free Tesla T4 GPU", "0"],
            ["3. Flask Backend & Responsive Frontend Dev", "7 Weeks", "3 Members, VS Code / Localhost", "0"],
            ["4. Integration, Defect Fixes & IEEE 829 Testing", "7 Weeks", "3 Members, Local PyTorch CPU", "0"],
            ["5. Documentation, Internet, Printing & Binding", "3 Weeks", "3 Members, Print/Binding Services", "6,500"],
            ["**TOTAL DIRECT STUDENT COST**", "**32 Weeks (Parallelized)**", "**3 FYP Members**", "**PKR 6,500**"],
        ],
        col_widths=[2.65, 1.15, 1.65, 1.10],
        caption="Table 2.17: Activity-Based Direct Cost Summary — PlantGuard AI",
        center_cols=[1, 3],
    )

    # ------------------------------------------------------------------
    # 2.4 TASK DEPENDENCY TABLE
    # ------------------------------------------------------------------
    add_h2(doc, "2.4 Task Dependency Table")
    cpm_rows, proj_dur = compute_cpm()
    full_names = {
        "A": "Requirements Gathering & Feasibility Analysis",
        "B": "Multi-Crop Dataset Acquisition (28,315 Images, 71 Classes)",
        "C": "Six-Phase Dataset Audit, Leakage Clustering & Cleaning",
        "D": "System Architecture & Responsive UI/UX Design",
        "E": "EfficientNet-B0 Baseline Audit & Colab GPU Fine-Tuning",
        "F": "Independent Test Evaluation & Checkpoint Verification",
        "G": "Flask REST API & HTML5/CSS3/JS Frontend Development",
        "H": "Model-Backend Integration & Preprocessing Alignment",
        "I": "IEEE Std 829 System Testing, Bug Remediation & Retesting",
        "J": "Final Documentation, Formatting & Defense Preparation",
    }
    dep_rows = [
        [r["id"], full_names[r["id"]], ", ".join(r["preds"]) if r["preds"] else "None", str(r["dur"])]
        for r in cpm_rows
    ]
    add_styled_table(
        doc,
        ["Task ID", "Activity / Task Name", "Immediate Predecessor", "Duration (Weeks)"],
        dep_rows,
        col_widths=[0.75, 3.35, 1.35, 1.10],
        caption="Table 2.18: Task Dependency Table (Activities A–J)",
        center_cols=[0, 2, 3],
    )
    add_para(
        doc,
        "Parallel execution maximizes schedule efficiency for a three-member team: Task A (Requirements) and Task B "
        "(Dataset Acquisition) launch simultaneously at Week 0; Task D (Architecture & UI Design) runs concurrently "
        "with Task C (Dataset Cleaning); and Task G (Web Development) executes in parallel with Tasks E and F "
        "(Model Fine-Tuning and Evaluation) before converging at Task H (System Integration)."
    )

    # ------------------------------------------------------------------
    # 2.5 CPM — CRITICAL PATH METHOD (Verified Exact Math)
    # ------------------------------------------------------------------
    add_h2(doc, "2.5 CPM — Critical Path Method")
    add_h3(doc, "2.5.1 Individual Activities")
    add_para(
        doc,
        "All ten work breakdown activities (A through J) listed in Table 2.18 define atomic, measurable project "
        "deliverables with explicit start prerequisites and durations expressed in weeks."
    )
    add_h3(doc, "2.5.2 Sequence of Activities")
    add_bullets(doc, [
        ("Data-Before-Training Gate: ", "Task E (Colab Fine-Tuning) cannot start until both Task C (Leak-Free Dataset Cleaning) and Task D (System Architecture) finish."),
        ("Integration Convergence: ", "Task H (End-to-End Integration) depends on both Task F (Verified Epoch 8 Checkpoint) and Task G (Flask/Frontend Implementation)."),
        ("Verification-Before-Submission: ", "Task J (Final Documentation & Defense) begins strictly after Task I (IEEE 829 Testing & Defect Closure)."),
    ])

    add_h3(doc, "2.5.3 Network Diagram")
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_2_1_cpm_network.png"),
        "Figure 2.3: Critical Path Method (CPM) Activity-on-Node Network Diagram (32 Weeks)",
        width_inches=6.5,
    )

    add_h3(doc, "2.5.4 Activity Completion Times")
    add_para(
        doc,
        "Completion times reflect realistic effort for three BSIT final-year students utilizing PyTorch pretrained "
        "weights, Google Colab's Tesla T4 GPU, and Flask's lightweight micro-framework. Heaviest time allocation "
        "occurs on dataset hygiene (12 weeks combined across Tasks B and C) and modeling/web engineering (Tasks E–G)."
    )

    add_h3(doc, "2.5.5 CPM Parameters and Critical Path Calculation")
    cpm_table_rows = []
    crit_highlight = {}
    for idx, r in enumerate(cpm_rows):
        cpm_table_rows.append([
            f"**{r['id']}**" if r["critical"] else r["id"],
            str(r["dur"]), str(r["es"]), str(r["ef"]), str(r["ls"]), str(r["lf"]),
            f"**{r['ts']}**" if r["critical"] else str(r["ts"]), str(r["fs"])
        ])
        if r["critical"]:
            crit_highlight[idx] = HEX_CRIT_ROW
    add_styled_table(
        doc,
        ["Activity", "Duration (w)", "ES", "EF", "LS", "LF", "Total Slack (TS)", "Free Slack (FS)"],
        cpm_table_rows,
        col_widths=[0.75, 0.90, 0.70, 0.70, 0.70, 0.70, 1.05, 1.05],
        caption="Table 2.19: CPM Forward/Backward Pass & Slack Schedule (Red-Tinted Rows = Critical Path, TS = 0)",
        highlight_rows=crit_highlight,
        center_cols=[0, 1, 2, 3, 4, 5, 6, 7],
    )

    add_h3(doc, "2.5.6 Critical Path")
    crit_seq = " -> ".join(r["id"] for r in cpm_rows if r["critical"])
    crit_sum = " + ".join(str(r["dur"]) for r in cpm_rows if r["critical"])
    add_callout(
        doc,
        f"Verified Critical Path: {crit_seq}",
        f"Minimum Project Completion Duration = {crit_sum} = {proj_dur} Weeks.\n"
        f"Any delay on activities B, C, E, F, H, I, or J directly delays final thesis submission."
    )

    add_h3(doc, "2.5.7 Slack Analysis")
    slack_rows = []
    slack_hl = {}
    for idx, r in enumerate(cpm_rows):
        status = "Critical (No Float)" if r["critical"] else f"Non-Critical (+{r['ts']}w Float)"
        slack_rows.append([r["id"], full_names[r["id"]], str(r["ts"]), str(r["fs"]), status])
        if r["critical"]:
            slack_hl[idx] = HEX_CRIT_ROW
    add_styled_table(
        doc,
        ["Task", "Activity Name", "Total Slack (w)", "Free Slack (w)", "Status"],
        slack_rows,
        col_widths=[0.55, 2.95, 0.90, 0.85, 1.30],
        caption="Table 2.20: Task Slack Analysis Summary",
        highlight_rows=slack_hl,
        center_cols=[0, 2, 3],
    )

    add_h3(doc, "2.5.8 Updating the CPM Diagram")
    add_para(
        doc,
        "Throughout the 32-week lifecycle, actual milestone dates were tracked against planned ES/EF baselines at "
        "every deliverable review. Non-critical slack on web frontend engineering (Task G, 7 weeks total slack) "
        "provided essential buffer capacity to execute an exhaustive six-phase dataset audit (Task C) and resolve "
        "backend preprocessing mismatches (Task I) without slipping the December 2026 submission deadline."
    )


# ==============================================================================
# CHAPTER 3: SECOND DELIVERABLE — OBJECT-ORIENTED REQUIREMENTS
# ==============================================================================
def build_chapter_3(doc, diag_dir):
    add_chapter(doc, "Chapter 3: Second Deliverable — Object-Oriented Requirements")

    add_h2(doc, "3.1 Introduction & Requirements Engineering Methodology")
    add_para(
        doc,
        "Requirements engineering translates agricultural user needs and machine learning constraints into precise, "
        "testable engineering specifications. For PlantGuard AI, requirements engineering followed a six-stage "
        "discipline—elicitation, analysis, formal specification, object-oriented modeling, validation, and "
        "traceability management—ensuring that every Flask endpoint, neural network behavior, and UI interaction "
        "maps cleanly to an implemented and verified artifact."
    )
    add_h3(doc, "3.1.1 Systems Specifications")
    add_para(
        doc,
        "The system specification defines PlantGuard AI's problem boundary, supported crop taxonomy (71 classes across "
        "20 crop species + Unknown Disease), input constraints, and diagnostic output contract."
    )
    add_h3(doc, "3.1.2 Identifying External Entities")
    add_para(
        doc,
        "External entities exist outside the system boundary and exchange inputs or outputs with PlantGuard AI. "
        "Identification is conducted in two passes: an unfiltered over-specification pass (Phase 1) followed by "
        "strict system-boundary refinement (Phase 2) that removes internal software modules and transient data objects."
    )
    add_h3(doc, "3.1.3 Context-Level Data Flow")
    add_para(
        doc,
        "At the context level, PlantGuard AI operates as a unified diagnostic process interacting with End Users "
        "(Farmers/Agronomists), Offline Dataset & Model Asset Sources, and the SMTP Notification Server (see Figure 5.2)."
    )
    add_h3(doc, "3.1.4 Capturing 'Shall' Statements")
    add_para(
        doc,
        "Mandatory behavioral and quality requirements are expressed as atomic, verifiable 'shall' statements "
        "(REQ-01 through REQ-16) traceable directly to implementation modules and IEEE 829 test cases."
    )
    add_h3(doc, "3.1.5 Allocating & Prioritizing Requirements")
    add_para(
        doc,
        "Each requirement is allocated to one or more UML Use Cases (UC-01 through UC-09) and ranked across three "
        "priority tiers (Highest, Medium, Lowest) to protect core classification reliability under schedule pressure."
    )
    add_h3(doc, "3.1.6 Requirements Traceability Matrix (RTM)")
    add_para(
        doc,
        "The RTM links every REQ-ID to its specification source, allocated use case, priority level, actual code "
        "module, and verified completion status."
    )

    # ------------------------------------------------------------------
    # 3.2 PLANTGUARD AI SYSTEM REQUIREMENTS (Cleaned — no "Example:")
    # ------------------------------------------------------------------
    add_h2(doc, "3.2 PlantGuard AI System Requirements")

    add_h3(doc, "3.2.1 Overview")
    add_para(
        doc,
        "PlantGuard AI is a browser-accessible web platform that accepts digital crop leaf images, validates and "
        "standardizes them, executes a fine-tuned 71-class PyTorch EfficientNet-B0 classifier, and presents an "
        "easily interpretable crop/disease diagnosis, confidence meter, top-3 ranked predictions, and recommended "
        "agronomic intervention."
    )

    add_h3(doc, "3.2.2 Existing System & Limitations")
    add_para(
        doc,
        "In conventional agricultural workflows, farmers diagnose foliar infections either through informal peer "
        "experience or by transporting physical leaf samples to district plant pathology laboratories. Manual "
        "scouting struggles to separate visually overlapping symptoms (such as Tomato Early Blight vs. Septoria "
        "Leaf Spot or Sugarcane Yellow vs. Mosaic), while laboratory testing introduces multi-day latency during "
        "which contagious spores spread across fields. Existing mobile tools often cover only narrow single-crop "
        "datasets, require mandatory account registration, or conceal model accuracy metrics. PlantGuard AI fills "
        "this gap by delivering transparent, multi-crop (20 species, 71 classes), zero-login web inference verified "
        "at 96.96% test accuracy."
    )

    add_h3(doc, "3.2.3 Scope of the System")
    add_bullets(doc, [
        ("Input Data Boundary: ", "Static digital leaf images in JPG, JPEG, PNG, WEBP, or BMP formats up to 16 MB."),
        ("Platform Boundary: ", "Web application served by Python Flask (localhost or WSGI cloud server) and accessed through standard desktop or mobile browsers without installing native apps."),
        ("Core Diagnostic Boundary: ", "71 closed-set classes (70 crop/disease/healthy labels across 20 crops plus Unknown Disease at index 57), top-3 softmax confidence scores, parsed crop/disease metadata, and actionable text treatment guidance."),
    ])

    add_h3(doc, "3.2.4 Summary of Initial Requirements")
    add_bullets(doc, [
        ("Image Upload & Validation Module: ", "Accept drag-and-drop or file-picker uploads, verify image extensions/MIME types and 16 MB ceiling, sanitize filenames, and reject invalid/corrupted uploads cleanly without server crashes."),
        ("Preprocessing & Alignment Module: ", "Correct smartphone camera EXIF orientation via ImageOps.exif_transpose(), convert images to 3-channel RGB, resize strictly to 224x224 matching Colab fine-tuning, and apply ImageNet normalization."),
        ("EfficientNet-B0 Classification Module: ", "Load verified 360-key weights under strict=True/weights_only=True, execute inference under torch.no_grad(), compute 71-way softmax probabilities, and extract top-3 predictions."),
        ("Label Parsing & Treatment Module: ", "Parse nested-parenthesis taxonomy names (e.g., Corn (maize), Cherry (including sour)) with zero parenthesis truncation and produce status-appropriate treatment advice."),
        ("Web Interface, Session Telemetry & Contact Module: ", "Provide responsive navigation across Home, How It Works (5-stage simulator), Workspace, About, FAQ, and Contact; expose /api/stats, /api/history, and /api/contact."),
    ])

    add_h3(doc, "3.2.5 Identifying External Entities")
    add_para(doc, "Phase 1 — Candidate Over-Specification from Problem Description:", bold_prefix="")
    add_bullets(doc, [
        "Farmer / Agricultural End User, Agronomist / Extension Officer, Uploaded Leaf Image File, Web Browser UI, Flask REST Controller, PIL Preprocessing Module, PyTorch EfficientNet-B0 Model, 71-Class Taxonomy JSON, Public Multi-Crop Dataset Sources, SMTP Email Server, Session History List.",
    ])
    add_para(doc, "Phase 2 — Refined True External Entities (Internal modules and transient data removed):", bold_prefix="")
    add_bullets(doc, [
        ("Farmer / End User: ", "Primary human actor who uploads leaf photos, views diagnostic outputs, browses guidance/FAQs, and submits contact inquiries."),
        ("Dataset & Model Asset Repository (Offline): ", "External academic agricultural datasets and Colab GPU training pipeline supplying verified .pth weights and class_names.json."),
        ("SMTP Mail Server / Agronomy Support Team: ", "External email infrastructure receiving formatted HTML/plain-text contact inquiries dispatched by POST /api/contact."),
    ])

    add_h3(doc, "3.2.6 Capture 'Shall' Statements")
    reqs = [
        ("REQ-01", "The system shall accept leaf image uploads via drag-and-drop or file selection through the web workspace.", "UC-01", "Highest", "app.py / script.js"),
        ("REQ-02", "The system shall validate image file formats (JPG, JPEG, PNG, WEBP, BMP) and enforce a 16 MB maximum upload size.", "UC-01", "Highest", "app.py (allowed_file)"),
        ("REQ-03", "The system shall display an immediate client-side leaf preview before dispatching the image to the server.", "UC-01", "Medium", "script.js (FileReader)"),
        ("REQ-04", "The system shall sanitize uploaded filenames using secure_filename and timestamp prefixes to prevent path traversal.", "UC-01", "Highest", "app.py (predict)"),
        ("REQ-05", "The system shall correct EXIF camera orientation using ImageOps.exif_transpose() and convert decoded images to 3-channel RGB.", "UC-02", "Highest", "model_engine.py"),
        ("REQ-06", "The system shall resize images to 224x224 pixels and apply ImageNet channel normalization matching Colab fine-tuning.", "UC-02", "Highest", "model_engine.py"),
        ("REQ-07", "The system shall reject corrupted, unreadable, or unsupported files with structured HTTP 400 JSON errors without crashing.", "UC-06", "Highest", "app.py / model_engine.py"),
        ("REQ-08", "The system shall load the verified 71-class EfficientNet-B0 checkpoint once per process using strict=True and weights_only=True.", "UC-03", "Highest", "model_engine.py"),
        ("REQ-09", "The system shall classify leaf tensors across 71 categories (20 crops + Unknown Disease) and compute softmax probabilities.", "UC-03", "Highest", "model_engine.py"),
        ("REQ-10", "The system shall extract and return the top-3 ranked predictions alongside percentage confidence scores.", "UC-05", "Highest", "model_engine.py"),
        ("REQ-11", "The system shall parse nested-parenthesis class names accurately into distinct crop, disease, and Healthy/Infected status fields.", "UC-04", "Highest", "model_engine.py (_parse_class_name)"),
        ("REQ-12", "The system shall display the diagnosis, animated confidence bar, top-3 breakdown, and actionable treatment guidance.", "UC-04", "Highest", "workspace.html / script.js"),
        ("REQ-13", "The system shall allow consecutive leaf scans via a one-click reset ('Perform New Scan') without reloading the server.", "UC-04", "Medium", "script.js"),
        ("REQ-14", "The system shall maintain in-memory session scan history and dashboard counters via GET /api/stats, GET /api/history, and DELETE endpoints.", "UC-07", "Medium", "app.py"),
        ("REQ-15", "The system shall provide responsive multi-section navigation (Home, How It Works 5-stage demo, Workspace, About, FAQ, Contact).", "UC-08", "Medium", "frontend/templates/*"),
        ("REQ-16", "The system shall validate and dispatch user contact inquiries via POST /api/contact using SMTP with a development simulation fallback.", "UC-09", "Lowest", "app.py (handle_contact)"),
    ]
    add_styled_table(
        doc,
        ["Req. ID", "Mandatory 'Shall' Statement"],
        [[r[0], r[1]] for r in reqs],
        col_widths=[0.85, 5.70],
        caption="Table 3.1: PlantGuard AI Functional 'Shall' Statements (REQ-01 – REQ-16)",
        center_cols=[0],
    )

    add_para(
        doc,
        "In addition to functional behavior, ten measurable Non-Functional Requirements (NFR-01 through NFR-10) "
        "govern accuracy, responsiveness, security, reproducibility, and browser compatibility (Table 3.2)."
    )
    add_styled_table(
        doc,
        ["NFR ID", "Quality Attribute", "Measurable Requirement & Verified Target"],
        [
            ["NFR-01", "Predictive Accuracy", "The deployed model shall achieve >= 90.0% accuracy and >= 0.90 Macro F1 on an independent leak-free test split (Verified: 96.96% accuracy / 0.9696 Macro F1)."],
            ["NFR-02", "Inference Latency", "Single-leaf diagnosis on standard CPU hardware shall complete within <= 2.0 seconds after initial singleton model load (Verified: ~0.15–0.50 s/image)."],
            ["NFR-03", "Memory Footprint", "Model weights on disk shall remain under 25 MB to permit lightweight single-host deployment (Verified: 16.70 MB / 4,098,499 parameters)."],
            ["NFR-04", "Training-Serving Parity", "Backend inference transforms shall match evaluation transforms identically, including EXIF rotation handling (Verified: max tensor diff = 0.0)."],
            ["NFR-05", "Upload Security", "The server shall enforce a strict 16 MB request cap, extension/MIME whitelisting, and Werkzeug secure_filename sanitization to mitigate path traversal."],
            ["NFR-06", "Fault Tolerance", "Corrupted, zero-byte, or non-image uploads shall never terminate the Flask server and shall return structured HTTP 400 JSON errors."],
            ["NFR-07", "Usability & Clarity", "A non-technical farmer shall be able to upload a leaf image and read crop, disease, status, confidence, and treatment within 3 clicks and without registration."],
            ["NFR-08", "Cross-Device Responsiveness", "All web pages shall render cleanly across desktop (>=1280 px) and mobile smartphone viewports without horizontal overflow."],
            ["NFR-09", "Audit Reproducibility", "All critical dataset, taxonomy, and weight files shall be tracked via immutable SHA-256 digests and deterministic random seeds (seed 42)."],
            ["NFR-10", "Privacy Minimization", "The application shall operate without storing user passwords, tracking profiles, or permanent personal databases."],
        ],
        col_widths=[0.75, 1.55, 4.25],
        caption="Table 3.2: PlantGuard AI Non-Functional Quality Requirements (NFR-01 – NFR-10)",
        center_cols=[0],
    )

    add_h3(doc, "3.2.7 Allocate Requirements")
    add_styled_table(
        doc,
        ["Req. ID", "Allocated Use Case", "Implementation Module"],
        [[r[0], r[2], r[4]] for r in reqs],
        col_widths=[0.85, 1.50, 4.20],
        caption="Table 3.3: Allocation of Requirements to Use Cases and Code Modules",
        center_cols=[0, 1],
    )

    add_h3(doc, "3.2.8 Prioritize Requirements")
    add_styled_table(
        doc,
        ["Req. ID", "Requirement Summary", "Priority"],
        [[r[0], r[1][:85] + ("..." if len(r[1]) > 85 else ""), r[3]] for r in reqs],
        col_widths=[0.85, 4.70, 1.00],
        caption="Table 3.4: Requirements Prioritization Matrix",
        center_cols=[0, 2],
    )

    add_h3(doc, "3.2.9 Requirements Traceability Matrix (RTM)")
    add_styled_table(
        doc,
        ["Req. ID", "Source", "Use Case", "Priority", "Verified Test Case", "Status"],
        [
            [r[0], "Spec 3.2.4", r[2], r[3],
             "PG-TC-001" if r[0] in ("REQ-01", "REQ-03", "REQ-08", "REQ-09", "REQ-10", "REQ-12")
             else ("PG-TC-002" if r[0] in ("REQ-02", "REQ-04", "REQ-07")
                   else ("PG-TC-003" if r[0] == "REQ-11"
                         else ("PG-TC-004" if r[0] in ("REQ-05", "REQ-06")
                               else ("PG-TC-007" if r[0] in ("REQ-14", "REQ-15")
                                     else ("PG-TC-008" if r[0] == "REQ-16" else "PG-TC-001"))))),
             "Verified"]
            for r in reqs
        ],
        col_widths=[0.75, 0.90, 0.85, 0.85, 1.15, 2.05],
        caption="Table 3.5: Complete Requirements Traceability Matrix (RTM) — All 16 Requirements Verified",
        center_cols=[0, 1, 2, 3, 4, 5],
    )

    add_h3(doc, "3.2.10 High-Level Use Case Diagram")
    add_para(
        doc,
        "Figure 3.1 illustrates the primary interactions between the Farmer/End User, the PlantGuard AI web system, "
        "and the external SMTP notification infrastructure."
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_3_1_usecase_highlevel.png"),
        "Figure 3.1: High-Level Use Case Diagram — PlantGuard AI",
        width_inches=6.2,
    )

    add_h3(doc, "3.2.11 Analysis-Level Use Case Diagram")
    add_para(
        doc,
        "Figure 3.2 decomposes core diagnostic workflows using UML <<include>> relationships for mandatory "
        "preprocessing, softmax scoring, and label parsing, alongside <<extend>> handling for invalid file rejection."
    )
    add_figure(
        doc,
        os.path.join(diag_dir, "fig_3_2_usecase_analysis.png"),
        "Figure 3.2: Analysis-Level Use Case Diagram — PlantGuard AI",
        width_inches=6.35,
    )

    add_h3(doc, "3.2.12 Use Case Descriptions")
    add_styled_table(
        doc,
        ["UC ID", "Use Case Name", "Primary Actor", "Description"],
        [
            ["UC-01", "Upload Leaf Image", "Farmer / End User", "User selects or drops a leaf photo (<=16 MB). Client validates extension/MIME and displays local preview before POST /api/predict."],
            ["UC-02", "Validate & Preprocess Image", "System (Backend)", "Backend verifies format, sanitizes filename, applies ImageOps.exif_transpose(), converts to RGB, resizes to 224x224, and applies ImageNet normalization."],
            ["UC-03", "Classify Leaf Disease", "Farmer / System", "PlantDiseaseEngine executes the 71-class EfficientNet-B0 model under torch.no_grad() and generates 71 class logits."],
            ["UC-04", "Display Diagnosis & Treatment", "Farmer / End User", "System parses crop, disease, and Healthy/Infected status (handling nested parentheses), selects treatment advice, and renders result cards."],
            ["UC-05", "Generate Top-3 Confidence Scores", "System", "Applies softmax over the 71 logits, ranks top-3 classes via torch.topk(), and animates the primary confidence progress bar."],
            ["UC-06", "Handle Invalid / Corrupted Input", "Farmer / System", "Detects unsupported extensions or unreadable image bytes and returns HTTP 400 JSON + frontend toast notification without crashing."],
            ["UC-07", "Manage Session Scan History", "Farmer / System", "Appends completed scans to in-memory scan_history, serves live totals via GET /api/stats and GET /api/history, and supports record clearing via DELETE."],
            ["UC-08", "Navigate Pages & Demo", "Farmer / End User", "Provides smooth hash scrolling and direct routing across Home, How It Works (5-stage animated demo), Workspace, About, FAQ, and Contact."],
            ["UC-09", "Submit Contact Inquiry", "Farmer / End User", "Validates name, email, and message on /contact and dispatches an HTML/text notification via POST /api/contact and Python smtplib."],
        ],
        col_widths=[0.65, 1.50, 1.15, 3.25],
        caption="Table 3.6: Summary Use Case Descriptions (UC-01 – UC-09)",
        center_cols=[0],
    )

    add_para(
        doc,
        "To bridge requirements analysis directly into object-oriented design, Tables 3.7 through 3.15 present "
        "fully dressed operational specifications—detailing actors, triggers, preconditions, main success steps, "
        "alternate/exception flows, and postconditions—for all nine system use cases (UC-01 through UC-09)."
    )
    expanded_ucs = [
        ("Table 3.7: Expanded Use Case Specification — UC-01 (Upload Leaf Image)", [
            ["Use Case ID & Name", "UC-01 — Upload Leaf Image"],
            ["Primary Actor & Trigger", "Farmer / End User; triggered when the user clicks 'Browse Files' or drags a photo onto the workspace dropzone."],
            ["Preconditions", "User has opened PlantGuard AI (/ or /workspace) in a modern browser and possesses a digital leaf photo."],
            ["Main Success Scenario", "1. User selects or drops a leaf photo.\n2. Client JavaScript inspects file MIME type and size (<=16 MB).\n3. Browser reads the file locally via FileReader API and renders the preview card (#previewCard).\n4. User verifies framing and clicks 'Analyze Plant' to dispatch multipart FormData to POST /api/predict."],
            ["Alternate / Exception Flows", "2a. Unsupported format or size >16 MB: Browser displays error toast immediately and retains dropzone state.\n4a. User clicks 'Change Image': Browser clears selectedFile and returns to dropzone without network traffic."],
            ["Postconditions", "A validated image file is transmitted securely to Flask POST /api/predict for server-side preprocessing."],
        ]),
        ("Table 3.8: Expanded Use Case Specification — UC-02 (Validate & Preprocess Image)", [
            ["Use Case ID & Name", "UC-02 — Validate & Preprocess Image"],
            ["Primary Actor & Trigger", "PlantGuard AI Backend (System); triggered automatically upon receipt of a POST /api/predict request."],
            ["Preconditions", "Flask WSGI server is active and receives a multipart file field ('file', 'fileInput', or 'image')."],
            ["Main Success Scenario", "1. Flask verifies extension/MIME via allowed_file() and enforces MAX_CONTENT_LENGTH (16 MB).\n2. Backend sanitizes filename using Werkzeug secure_filename and prepends a YYYYMMDD_HHMMSS timestamp.\n3. Uploaded image is saved in UPLOAD_FOLDER.\n4. PlantDiseaseEngine.preprocess_image() opens the file via Pillow, applies ImageOps.exif_transpose(), converts to 3-channel RGB, resizes to (224, 224), converts to tensor, and normalizes with ImageNet channel statistics."],
            ["Alternate / Exception Flows", "1a. Missing or unsupported file: Returns HTTP 400 JSON error.\n4a. Truncated or undecodable binary file: Raises ValueError caught by Flask, returning HTTP 400 JSON without crashing."],
            ["Postconditions", "A clean float32 tensor of shape (1, 3, 224, 224) is ready on the target compute device (CPU/CUDA)."],
        ]),
        ("Table 3.9: Expanded Use Case Specification — UC-03 (Classify Leaf Disease)", [
            ["Use Case ID & Name", "UC-03 — Classify Leaf Disease"],
            ["Primary Actor & Trigger", "PlantGuard AI Inference Engine; triggered immediately after UC-02 generates a valid input tensor."],
            ["Preconditions", "Verified weights (plantguard_efficientnet.pth) and class_names.json (71 labels) are accessible on disk."],
            ["Main Success Scenario", "1. Engine verifies singleton _model status; on first request, loads 360 state-dict keys with strict=True and weights_only=True in eval() mode.\n2. Executes forward inference inside torch.no_grad() to obtain 71 raw class logits.\n3. Applies softmax activation across all 71 logits to generate calibrated class probabilities.\n4. Extracts the Top-3 highest-probability class indices and percentages."],
            ["Alternate / Exception Flows", "1a. If PyTorch is unavailable in a lightweight deployment environment, the documented fallback branch prevents an unhandled crash (verified inactive locally)."],
            ["Postconditions", "Ranked Top-3 class indices and calibrated percentage scores are forwarded to UC-04."],
        ]),
        ("Table 3.10: Expanded Use Case Specification — UC-04 (Display Diagnosis & Treatment)", [
            ["Use Case ID & Name", "UC-04 — Display Diagnosis & Treatment"],
            ["Primary Actor & Trigger", "Farmer / End User & Frontend Controller; triggered when POST /api/predict returns HTTP 200 JSON."],
            ["Preconditions", "UC-03 completed inference and returned Top-3 class indices and probabilities."],
            ["Main Success Scenario", "1. Backend parses each class label with balanced right-to-left parenthesis scanning into exact crop, disease, and Healthy/Infected status.\n2. Backend constructs status-appropriate preventive or interventional agronomic guidance.\n3. Flask appends a ScanRecord to in-memory scan_history and transmits JSON response.\n4. Frontend hides loading spinner, displays crop/disease/status badges, animates confidence bar, lists Top-3 predictions, shows treatment card, and presents 'Perform New Scan'."],
            ["Alternate / Exception Flows", "1a. Prediction is index 57 ('Unknown Disease'): System sets crop='Unknown', status='Infected' as a cautionary warning, and surfaces Top-3 alternatives for user inspection."],
            ["Postconditions", "User receives clear diagnostic output and can immediately initiate another leaf scan."],
        ]),
        ("Table 3.11: Expanded Use Case Specification — UC-05 (Generate Top-3 Confidence Scores)", [
            ["Use Case ID & Name", "UC-05 — Generate Top-3 Confidence Scores"],
            ["Primary Actor & Trigger", "PlantGuard AI Inference Engine; triggered automatically inside UC-03 after forward logits are computed."],
            ["Preconditions", "EfficientNet-B0 outputs finite 71-dimensional class logits for the preprocessed leaf tensor."],
            ["Main Success Scenario", "1. Engine computes calibrated softmax probabilities across all 71 output classes.\n2. Extracts the 3 highest-scoring indices and probabilities in descending order.\n3. Formats each candidate with balanced crop/disease names and rounded percentages.\n4. Browser animates the Top-1 confidence progress meter and renders the Top-3 ranking cards."],
            ["Alternate / Exception Flows", "1a. Close runner-up probabilities (e.g., intra-crop Pumpkin or Rice diseases): All 3 scores remain clearly visible so agronomists can compare competing hypotheses."],
            ["Postconditions", "Transparent probabilistic confidence rankings are delivered alongside the primary diagnosis."],
        ]),
        ("Table 3.12: Expanded Use Case Specification — UC-06 (Handle Invalid / Corrupted Input)", [
            ["Use Case ID & Name", "UC-06 — Handle Invalid / Corrupted Input"],
            ["Primary Actor & Trigger", "Farmer / End User & Flask Validation Layer; triggered when an unsupported, oversized, or damaged file is uploaded."],
            ["Preconditions", "User attempts to drop, select, or POST an invalid file to the workspace or /api/predict."],
            ["Main Success Scenario", "1. Client JavaScript rejects non-image MIME types or files >16 MB immediately with an error toast.\n2. For direct API requests, Flask checks allowed_file() and MAX_CONTENT_LENGTH.\n3. Pillow context manager traps truncated/corrupted image bytes and raises ValueError.\n4. Server returns structured HTTP 400 JSON with a plain-English error message and keeps running cleanly."],
            ["Alternate / Exception Flows", "2a. Payload exceeds 16 MB: Werkzeug returns HTTP 413 Request Entity Too Large prior to inference."],
            ["Postconditions", "Invalid payload is safely rejected with zero server downtime and clear user guidance."],
        ]),
        ("Table 3.13: Expanded Use Case Specification — UC-07 (Manage Session Scan History)", [
            ["Use Case ID & Name", "UC-07 — Manage Session Scan History"],
            ["Primary Actor & Trigger", "Farmer / System; triggered automatically after each successful scan or via GET/DELETE /api/history & GET /api/stats."],
            ["Preconditions", "Flask server is running with in-memory scan_history initialized."],
            ["Main Success Scenario", "1. After each prediction, Flask prepends a timestamped ScanRecord to scan_history[0].\n2. GET /api/stats computes total healthy vs. infected counts for dashboard telemetry.\n3. GET /api/history returns chronological session records.\n4. DELETE /api/history/<id> or /api/history/clear removes individual or all session entries."],
            ["Alternate / Exception Flows", "4a. Request specifies nonexistent record ID: Backend returns HTTP 404 ('Record not found')."],
            ["Postconditions", "Session telemetry and scan history stay accurate without attaching a heavyweight database server."],
        ]),
        ("Table 3.14: Expanded Use Case Specification — UC-08 (Navigate Pages & Interactive Demo)", [
            ["Use Case ID & Name", "UC-08 — Navigate Pages & Interactive Demo"],
            ["Primary Actor & Trigger", "Farmer / End User; triggered via navbar links, mobile hamburger menu, smooth scroll anchors, or /howitworks."],
            ["Preconditions", "Application is open in a desktop or mobile browser."],
            ["Main Success Scenario", "1. User clicks navigation links (Home, How It Works, Workspace, About, FAQ, Contact).\n2. ScrollSpy highlights active section links dynamically while scrolling.\n3. On How It Works, the interactive 5-stage workflow simulator cycles smoothly through Upload -> Preview -> AI Analysis -> Diagnosis."],
            ["Alternate / Exception Flows", "1a. Direct deep-link URL (e.g., /workspace or /faq): Flask renders the corresponding HTML5 template directly; unknown /page/<name> routes return HTTP 404."],
            ["Postconditions", "User navigates all platform capabilities within one or two clicks on any screen size."],
        ]),
        ("Table 3.15: Expanded Use Case Specification — UC-09 (Submit Contact Inquiry)", [
            ["Use Case ID & Name", "UC-09 — Submit Contact Inquiry"],
            ["Primary Actor & Trigger", "Farmer / Agronomist; triggered when submitting the feedback form on /contact."],
            ["Preconditions", "User opens the Contact page and enters name, email address, and message."],
            ["Main Success Scenario", "1. Frontend validates non-empty fields and sends JSON payload to POST /api/contact.\n2. Backend trims and re-validates all required inputs.\n3. Email dispatcher formats both plain-text and styled HTML email notifications.\n4. If SMTP credentials are configured, dispatches via TLS SMTP; otherwise logs structured development simulation output and returns HTTP 200."],
            ["Alternate / Exception Flows", "2a. Blank input field: Returns HTTP 400 ('All fields are required').\n4a. SMTP network failure: Returns HTTP 500 JSON with diagnostic error."],
            ["Postconditions", "User receives immediate confirmation banner and inquiry is forwarded to the support team."],
        ]),
    ]
    for cap, rows in expanded_ucs:
        add_styled_table(doc, ["Specification Field", "Operational Detail"], rows, col_widths=[1.65, 4.90], caption=cap)
