"""
PlantGuard AI — Master Academic FYP Documentation Builder
Run: python docs/doc_build/build_plantguard_docx.py
Generates: docs/PlantGuard_AI_Documentation.docx
"""

import os
import sys

BUILD_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.dirname(BUILD_DIR)
PROJECT_ROOT = os.path.dirname(DOCS_DIR)
DIAG_DIR = os.path.join(BUILD_DIR, "diagrams")
LOGO_PATH = os.path.join(BUILD_DIR, "college_logo.png")
OUT_DOCX = os.path.join(DOCS_DIR, "PlantGuard_AI_Documentation.docx")

if BUILD_DIR not in sys.path:
    sys.path.insert(0, BUILD_DIR)

from doc_helpers import configure_document, populate_hyperlinked_toc
from chapters_part1 import build_front_matter, build_chapter_1, build_chapter_2, build_chapter_3
from chapters_part2 import build_chapter_4, build_chapter_5, build_chapter_6
from chapters_part3 import build_chapter_7


FIGURES_INDEX = [
    ["Figure 1.1", "PlantGuard AI Five-Layer System Architecture", "1.5"],
    ["Figure 1.2", "PlantGuard AI 32-Week Project Gantt Chart (Feb 2026 – Dec 2026)", "1.6"],
    ["Figure 2.1", "Colab Tesla T4 Fine-Tuning Curves — Loss, Accuracy & Val Macro F1 (Epochs 0–10)", "2.3.3"],
    ["Figure 2.2", "Baseline vs. Fine-Tuned Accuracy Progression & 10 Lowest Test F1 Classes", "2.3.3"],
    ["Figure 2.3", "Critical Path Method (CPM) Activity-on-Node Network Diagram (32 Weeks)", "2.5.3"],
    ["Figure 3.1", "High-Level Use Case Diagram — PlantGuard AI", "3.2.10"],
    ["Figure 3.2", "Analysis-Level Use Case Diagram — PlantGuard AI", "3.2.11"],
    ["Figure 4.1", "Object-Oriented Domain Model — PlantGuard AI", "4.2"],
    ["Figure 4.2", "System Sequence Diagram (SSD) — Multi-Crop Leaf Disease Diagnosis", "4.3.1"],
    ["Figure 4.3", "System Sequence Diagram (SSD) — Session Telemetry, History & Contact Dispatch", "4.3.2"],
    ["Figure 4.4", "UML Sequence Diagram — End-to-End Leaf Diagnosis Pipeline (POST /api/predict)", "4.4.1"],
    ["Figure 4.5", "UML Sequence Diagram — Invalid File Rejection & Closed-Set Unknown Disease Flow", "4.4.2"],
    ["Figure 4.6", "UML Collaboration Diagram — PlantGuard AI Diagnostic Subsystem", "4.5"],
    ["Figure 4.7", "Three-Layer Design Class Diagram — PlantGuard AI", "4.7.3"],
    ["Figure 4.8", "State Transition Diagram — Leaf Analysis Session Lifecycle", "4.8.1"],
    ["Figure 4.9", "State Transition Diagram — PlantDiseaseEngine Lifecycle", "4.8.2"],
    ["Figure 5.1", "Conceptual Entity-Relationship Diagram (ERD) — Optional Persistence Schema", "5.2"],
    ["Figure 5.2", "Context-Level Data Flow Diagram (Level 0 DFD) — PlantGuard AI", "5.3.1"],
    ["Figure 5.3", "Level 1 Data Flow Diagram — PlantGuard AI", "5.3.2"],
    ["Figure 5.4", "Level 2 Data Flow Diagram — Preprocessing & 71-Class Neural Inference", "5.3.3"],
    ["Figure 6.1", "Site Map — PlantGuard AI Web Application Structure", "6.2"],
    ["Figure 6.2", "PlantGuard AI Real Working UI Storyboard — Six-Screen User Journey", "6.3"],
    ["Figure 6.3", "Live Application Screenshots — Landing Hero & Uploaded Leaf Preview", "6.3"],
    ["Figure 6.4", "Live PyTorch EfficientNet-B0 Diagnosis Output (Sugarcane Yellow — 98.6%)", "6.3"],
    ["Figure 6.5", "Live Application Screenshots — Interactive 5-Stage Simulator & Upload Dropzone", "6.3"],
    ["Figure 6.6", "Live Application Screenshot — Contact & Feedback Support Interface (/contact)", "6.3"],
    ["Figure 6.7", "Navigational Map — PlantGuard AI Web Application Workflow", "6.4"],
]

TABLES_INDEX = [
    ["Table 1.1", "Project Overview Statement — PlantGuard AI", "1.3"],
    ["Tables 1.2–1.3", "Workspace Directory Structure & Complete 20-Crop, 71-Class Taxonomy", "1.5"],
    ["Tables 1.4–1.7", "Hardware, Software, Tools, and Comparative Literature Evaluation", "1.7–1.9"],
    ["Tables 2.1–2.6", "Feasibility Matrices (Technical, Economic, Schedule, Legal) & Risk Register", "2.1"],
    ["Tables 2.7–2.8", "Unadjusted Function Point (UFP) & Value Adjustment Factor (VAF) Tables", "2.3.1"],
    ["Tables 2.9–2.12", "Six-Phase Audit, Clean Splits, QA Verification & Complete 71-Class Counts", "2.3.3"],
    ["Tables 2.13–2.17", "Baseline vs. Fine-Tuned, Hyperparameters, Epoch 0–10 Log, Weakest 10 & ABC", "2.3.3"],
    ["Tables 2.18–2.20", "Task Dependency Table (A–J), CPM Forward/Backward Pass & Slack Analysis", "2.4–2.5"],
    ["Tables 3.1–3.2", "Functional 'Shall' Statements (REQ-01–16) & Non-Functional Reqs (NFR-01–10)", "3.2.6"],
    ["Tables 3.3–3.5", "Requirements Allocation, Prioritization & Complete Traceability Matrix (RTM)", "3.2.7–3.2.9"],
    ["Tables 3.6–3.15", "Use Case Summary (UC-01–09) & All 9 Expanded Use Case Specifications", "3.2.12"],
    ["Table 4.1", "PlantGuard AI Domain Entity Summary", "4.2.1"],
    ["Tables 4.2–4.7", "Operation Contracts 1–6 (predict, preprocess, analyze, contact, parse, stats)", "4.6"],
    ["Tables 4.8–4.9", "Architectural Class Responsibilities & POST /api/predict JSON Schema", "4.7"],
    ["Tables 4.10–4.12", "Active ScanRecord Schema, Model Assets & Applied Software Design Patterns", "4.9–4.10"],
    ["Tables 5.1–5.3", "Conceptual ERD Entities, State Transition Table & Security Hardening Controls", "5.2–5.5"],
    ["Tables 5.4–5.8", "Component Functional Specifications (4 Core Modules) & Flask REST API Routes", "5.6"],
    ["Tables 6.1–6.4", "UI Component Legend, Usability Principles, Page Specs & UI Traceability Matrix", "6.3–6.5"],
    ["Tables 7.1–7.10", "IEEE 829 Test Plan (PG-TP-001) & Test Design Specification (PG-TDS-001)", "7.2–7.3"],
    ["Tables 7.11–7.20", "Test Case Specifications (PG-TC-001 – PG-TC-010)", "7.4"],
    ["Tables 7.21–7.25", "Transmittal Register, Test Log, Sampler Dry-Run, Label Parser & Smoke Tests", "7.6–7.7"],
    ["Tables 7.26–7.30", "Incident Reports (PG-TIR-001/002), Summary Metrics, Effort & Final Approvals", "7.8–7.9"],
]


def main():
    if not os.path.isfile(LOGO_PATH) or not os.path.isdir(DIAG_DIR):
        import generate_diagrams as gd
        gd.extract_college_logo()
        gd.make_fig_1_1_architecture()
        gd.make_fig_1_2_gantt()
        gd.make_fig_2_1_cpm_network()
        gd.make_fig_3_1_usecase_highlevel()
        gd.make_fig_3_2_usecase_analysis()
        gd.make_fig_4_1_domain_model()
        gd.make_sequence_diagrams()
        gd.make_fig_4_6_collaboration()
        gd.make_fig_4_7_class_diagram()
        gd.make_fig_4_8_state_session()
        gd.make_fig_4_9_state_engine()
        gd.make_fig_5_1_erd()
        gd.make_fig_5_2_dfd_context()
        gd.make_fig_5_3_dfd_level1()
        gd.make_fig_5_4_dfd_level2()
        gd.make_fig_6_1_sitemap()
        gd.make_fig_6_2_storyboards()
        gd.make_fig_6_3_nav_map()
        gd.make_fig_app_b_training_curves()
        gd.make_fig_app_b_comparison()

    doc = configure_document()
    build_front_matter(doc, LOGO_PATH, FIGURES_INDEX, TABLES_INDEX)
    build_chapter_1(doc, DIAG_DIR)
    build_chapter_2(doc, DIAG_DIR)
    build_chapter_3(doc, DIAG_DIR)
    build_chapter_4(doc, DIAG_DIR)
    build_chapter_5(doc, DIAG_DIR)
    build_chapter_6(doc, DIAG_DIR)
    build_chapter_7(doc)

    toc_count = populate_hyperlinked_toc(doc)
    print(f"[OK] Populated hyperlinked Table of Contents with {toc_count} clickable bookmarked entries.")

    os.makedirs(DOCS_DIR, exist_ok=True)
    target_path = OUT_DOCX
    try:
        doc.save(target_path)
    except PermissionError:
        target_path = os.path.join(DOCS_DIR, "PlantGuard_AI_Documentation_Updated.docx")
        doc.save(target_path)
        print(f"[NOTE] Original DOCX locked by open Word window; saved updated copy to: {target_path}")
    sz = os.path.getsize(target_path)
    print(f"[SUCCESS] Generated {target_path} ({sz:,} bytes / {sz / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
