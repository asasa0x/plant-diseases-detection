// ============================================================
// PlantGuard AI — Master Frontend Script
// Universal Multi-Crop Plant Disease Detection System (71+ Classes)
// Navbar Smooth Scroll, ScrollSpy & AI Analysis Engine
// ============================================================

// Auto-detect API base URL (empty string for relative path on any port)
const API_BASE = '';

document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initScrollSpy();
    initProcedureSimulator();
    initUploadEngine();
    initContactForm();
    loadDashboardStats();
});

// ============================================================
// 1. NAVBAR NAVIGATION & SMOOTH SCROLLING
// ============================================================

function initNavigation() {
    const burger   = document.getElementById('burgerBtn') || document.querySelector('.burger');
    const navLinks = document.getElementById('navLinks');

    // ── Mobile Burger Toggle ──
    if (burger && navLinks) {
        burger.onclick = () => {
            navLinks.classList.toggle('nav-open');
            burger.classList.toggle('open');
        };
    }

    // ── Handle Nav and CTA link clicks ──
    document.addEventListener('click', (e) => {
        const link = e.target.closest('a');
        if (!link) return;

        const href = link.getAttribute('href');
        if (!href) return;

        // In-page hash scroll (e.g. "#howitworks", "#workspace")
        if (href.startsWith('#')) {
            const targetId = href.substring(1);
            const targetEl = document.getElementById(targetId);
            if (targetEl) {
                e.preventDefault();

                // Close mobile menu if open
                if (navLinks && navLinks.classList.contains('nav-open')) {
                    navLinks.classList.remove('nav-open');
                    if (burger) burger.classList.remove('open');
                }

                // Smooth scroll to target section with offset
                targetEl.scrollIntoView({ behavior: 'smooth', block: 'start' });

                // Update active link
                document.querySelectorAll('.nav-links a').forEach(a => a.classList.remove('active'));
                const matchedNav = document.querySelector(`.nav-links a[href="${href}"]`);
                if (matchedNav) matchedNav.classList.add('active');

                // Update URL hash without jumping
                history.pushState(null, '', href);
            }
        }
    });

    // Check if page loaded with a hash in URL (e.g. home.html#workspace)
    if (window.location.hash) {
        setTimeout(() => {
            const targetEl = document.querySelector(window.location.hash);
            if (targetEl) {
                targetEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
        }, 150);
    }
}

// ============================================================
// 2. SCROLLSPY — Highlight active navbar link on scroll
// ============================================================

function initScrollSpy() {
    const sections = document.querySelectorAll('header[id], section[id]');
    const navItems = document.querySelectorAll('.nav-links a[href^="#"]');

    if (!sections.length || !navItems.length) return;

    window.addEventListener('scroll', () => {
        let current = '';
        const scrollPosition = window.pageYOffset + 120;

        sections.forEach(section => {
            const sectionTop = section.offsetTop;
            const sectionHeight = section.clientHeight;
            if (scrollPosition >= sectionTop && scrollPosition < sectionTop + sectionHeight) {
                current = section.getAttribute('id');
            }
        });

        if (current) {
            navItems.forEach(item => {
                item.classList.remove('active');
                if (item.getAttribute('href') === `#${current}`) {
                    item.classList.add('active');
                }
            });
        }
    }, { passive: true });
}

// ============================================================
// 3. REAL WORKFLOW VIDEO DEMONSTRATION ENGINE
// ============================================================

function initProcedureSimulator() {
    const simBoxes = document.querySelectorAll('.procedure-sim-box');
    if (!simBoxes.length) return;

    simBoxes.forEach(simBox => {
        const stages = [
            simBox.querySelector('#simStage1'),
            simBox.querySelector('#simStage2'),
            simBox.querySelector('#simStage3'),
            simBox.querySelector('#simStage4'),
            simBox.querySelector('#simStage5')
        ];
        const timelineSteps = simBox.querySelectorAll('.sim-timeline-step');
        const badge = simBox.querySelector('#simBadge');
        const cursor = simBox.querySelector('.sim-cursor');

        if (!stages[0] || !cursor) return;

        let currentStageIndex = 0;

        function showStage(stageIdx) {
            stages.forEach((st, idx) => {
                if (!st) return;
                if (idx === stageIdx) {
                    st.classList.add('active');
                } else {
                    st.classList.remove('active');
                }
            });

            timelineSteps.forEach((step, idx) => {
                if (idx === stageIdx) {
                    step.classList.add('active');
                } else {
                    step.classList.remove('active');
                }
            });

            // Badge text updates
            const badgeLabels = [
                'STEP 1/5: INGEST',
                'STEP 2/5: SELECT',
                'STEP 3/5: PREVIEW',
                'STEP 4/5: INFERENCE',
                'STEP 5/5: OUTPUT'
            ];
            if (badge) badge.innerHTML = `<i class="fas fa-circle" style="font-size:6px;"></i> ${badgeLabels[stageIdx] || 'ACTIVE'}`;

            // Animate Cursor per stage
            if (stageIdx === 0) {
                cursor.style.opacity = '1';
                cursor.style.top = '68%';
                cursor.style.left = '52%';
                setTimeout(() => triggerCursorClick(cursor), 1200);
            } else if (stageIdx === 1) {
                cursor.style.opacity = '1';
                cursor.style.top = '62%';
                cursor.style.left = '76%';
                setTimeout(() => triggerCursorClick(cursor), 1200);
            } else if (stageIdx === 2) {
                cursor.style.opacity = '1';
                cursor.style.top = '68%';
                cursor.style.left = '64%';
                setTimeout(() => triggerCursorClick(cursor), 1200);
            } else if (stageIdx === 3) {
                cursor.style.opacity = '0';
            } else if (stageIdx === 4) {
                cursor.style.opacity = '1';
                cursor.style.top = '86%';
                cursor.style.left = '50%';
                setTimeout(() => triggerCursorClick(cursor), 2000);
            }
        }

        function triggerCursorClick(cursorEl) {
            cursorEl.classList.add('clicking');
            setTimeout(() => {
                cursorEl.classList.remove('clicking');
            }, 350);
        }

        // Start cycle loop
        showStage(0);
        setInterval(() => {
            currentStageIndex = (currentStageIndex + 1) % 5;
            showStage(currentStageIndex);
        }, 2600);
    });
}

// ============================================================
// 4. TOAST NOTIFICATION SYSTEM
// ============================================================

function showToast(message, type = 'info', durationMs = 3500) {
    const existing = document.querySelector('.toast');
    if (existing) existing.remove();

    const icons = {
        success : 'fa-check-circle',
        error   : 'fa-exclamation-circle',
        info    : 'fa-info-circle'
    };

    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.setAttribute('role', 'alert');
    toast.setAttribute('aria-live', 'polite');
    toast.innerHTML = `<i class="fas ${icons[type] || icons.info}"></i> ${message}`;
    document.body.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateX(120px)';
        toast.style.transition = 'all 0.35s ease';
        setTimeout(() => toast.remove(), 400);
    }, durationMs);
}

// ============================================================
// 5. UPLOAD & AI ANALYSIS ENGINE
// ============================================================

function initUploadEngine() {
    const dropZone     = document.getElementById('dropZone');
    const fileInput    = document.getElementById('fileInput') || document.getElementById('file');
    const browseBtn    = document.getElementById('browseBtn');

    const previewCard  = document.getElementById('previewCard');
    const previewImage = document.getElementById('previewImage') || document.getElementById('previewImg');
    const changeBtn    = document.getElementById('changeBtn');
    const analyzeBtn   = document.getElementById('analyzeBtn');

    const loadingSection = document.getElementById('loadingSection');
    const progressFill   = document.querySelector('.progress-fill');

    const resultSection   = document.getElementById('resultSection');
    const statusValue     = document.getElementById('statusValue')     || document.getElementById('status');
    const cropValue       = document.getElementById('cropValue')       || document.getElementById('crop');
    const diseaseValue    = document.getElementById('diseaseValue')    || document.getElementById('disease');
    const confidenceValue = document.getElementById('confidenceValue') || document.getElementById('confidence');
    const confidenceFill  = document.getElementById('confidenceFill');
    const treatmentValue  = document.getElementById('treatmentValue');
    const topPredictionsCard = document.getElementById('topPredictionsCard');
    const topPredictionsList = document.getElementById('topPredictionsList');
    const newAnalysisBtn  = document.getElementById('newAnalysisBtn');

    let selectedFile = null;

    if (!fileInput) return;

    if (browseBtn) {
        browseBtn.onclick = (e) => {
            e.preventDefault();
            e.stopPropagation();
            fileInput.click();
        };
    }

    if (dropZone) {
        dropZone.onclick = (e) => {
            if (e.target !== browseBtn && !browseBtn?.contains(e.target)) {
                fileInput.click();
            }
        };

        ['dragenter', 'dragover'].forEach(evt => {
            dropZone.addEventListener(evt, (e) => {
                e.preventDefault();
                dropZone.classList.add('drag-over');
            }, false);
        });

        ['dragleave', 'drop'].forEach(evt => {
            dropZone.addEventListener(evt, (e) => {
                e.preventDefault();
                dropZone.classList.remove('drag-over');
            }, false);
        });

        dropZone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            if (dt.files && dt.files[0]) {
                handleSelectedFile(dt.files[0]);
            }
        });
    }

    fileInput.onchange = (e) => {
        if (e.target.files && e.target.files[0]) {
            handleSelectedFile(e.target.files[0]);
        }
    };

    function handleSelectedFile(file) {
        const ALLOWED_EXTS = ['jpg', 'jpeg', 'png', 'webp', 'bmp', 'jfif', 'tif', 'tiff', 'gif', 'avif', 'heic', 'heif', 'pjpeg', 'pjp'];
        const MAX_SIZE_MB   = 16;

        const fileExt = (file.name && file.name.includes('.')) ? file.name.split('.').pop().toLowerCase() : '';
        const isImage = (file.type && file.type.startsWith('image/')) || ALLOWED_EXTS.includes(fileExt);

        if (!isImage) {
            showToast('Invalid file type. Please select a valid plant leaf image (JPG, PNG, WEBP, etc.).', 'error');
            return;
        }
        if (file.size > MAX_SIZE_MB * 1024 * 1024) {
            showToast(`File too large (${(file.size / 1048576).toFixed(1)} MB). Maximum allowed is ${MAX_SIZE_MB} MB.`, 'error');
            return;
        }

        selectedFile = file;

        const reader = new FileReader();
        reader.onload = (e) => {
            if (previewImage) {
                previewImage.src = e.target.result;
                previewImage.style.display = 'block';
            }
            if (dropZone)      dropZone.classList.add('hidden');
            if (previewCard)   previewCard.classList.remove('hidden');
            if (resultSection) resultSection.classList.add('hidden');
            if (topPredictionsCard) topPredictionsCard.classList.add('hidden');
        };
        reader.readAsDataURL(file);
    }

    if (changeBtn) {
        changeBtn.onclick = () => {
            selectedFile       = null;
            if (fileInput)     fileInput.value = '';
            if (previewCard)   previewCard.classList.add('hidden');
            if (dropZone)      dropZone.classList.remove('hidden');
            if (resultSection) resultSection.classList.add('hidden');
        };
    }

    if (analyzeBtn) {
        analyzeBtn.onclick = (e) => {
            e.preventDefault();
            if (!selectedFile && fileInput && fileInput.files[0]) {
                selectedFile = fileInput.files[0];
            }
            if (!selectedFile) {
                showToast('Please upload or select a plant leaf image first.', 'error');
                return;
            }
            runAnalysis(selectedFile);
        };
    }

    if (newAnalysisBtn) {
        newAnalysisBtn.onclick = () => {
            selectedFile = null;
            if (fileInput)     fileInput.value = '';
            if (resultSection) resultSection.classList.add('hidden');
            if (previewCard)   previewCard.classList.add('hidden');
            if (dropZone)      dropZone.classList.remove('hidden');
            const target = document.getElementById('uploadSection') || document.getElementById('workspace');
            if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        };
    }

    function runAnalysis(file) {
        if (previewCard) previewCard.classList.add('hidden');
        if (loadingSection) {
            loadingSection.classList.remove('hidden');
            loadingSection.style.display = 'block';
        }
        if (resultSection) resultSection.classList.add('hidden');

        let progress = 8;
        if (progressFill) progressFill.style.width = '8%';
        const progressInterval = setInterval(() => {
            progress += Math.random() * 10 + 5;
            if (progress > 88) {
                progress = 88;
                clearInterval(progressInterval);
            }
            if (progressFill) progressFill.style.width = `${progress}%`;
        }, 220);

        const formData = new FormData();
        formData.append('file', file);

        fetch(`${API_BASE}/api/predict`, {
            method : 'POST',
            body   : formData
        })
        .then(res => {
            if (!res.ok) return res.json().then(err => { throw err; });
            return res.json();
        })
        .then(data => {
            clearInterval(progressInterval);
            if (progressFill) progressFill.style.width = '100%';

            setTimeout(() => {
                if (loadingSection) {
                    loadingSection.classList.add('hidden');
                    loadingSection.style.display = 'none';
                }
                if (data.success) {
                    const leafImgSrc = data.image_path || (previewImage ? previewImage.src : '');
                    displayResults(data.data, leafImgSrc);
                } else {
                    showToast(`Analysis error: ${data.error || 'Failed to analyze image'}`, 'error', 6000);
                    if (previewCard) previewCard.classList.remove('hidden');
                }
            }, 450);
        })
        .catch(err => {
            clearInterval(progressInterval);
            if (loadingSection) {
                loadingSection.classList.add('hidden');
                loadingSection.style.display = 'none';
            }
            if (previewCard) previewCard.classList.remove('hidden');

            const errMsg = (err && err.error)
                ? `Server error: ${err.error}`
                : 'Connection failed. Is the Flask server running at http://127.0.0.1:5000?';
            showToast(errMsg, 'error', 6000);
            console.error('Predict error:', err);
        });
    }

    function displayResults(res, imageSrc = '') {
        const resultImg = document.getElementById('resultImagePreview');
        if (resultImg) {
            const fallbackSrc = (previewImage && previewImage.src) ? previewImage.src : '';
            resultImg.src = imageSrc || fallbackSrc;
        }

        if (statusValue) {
            statusValue.innerText = res.status;
            statusValue.className = 'result-value ' +
                (res.status === 'Healthy' ? 'status-healthy' : 'status-infected');
        }

        if (cropValue)       cropValue.innerText       = res.crop     || '—';
        if (diseaseValue)    diseaseValue.innerText    = res.disease  || '—';
        if (confidenceValue) confidenceValue.innerText = `${res.confidence}%`;

        if (confidenceFill) {
            confidenceFill.style.transition = 'none';
            confidenceFill.style.width      = '0%';
            requestAnimationFrame(() => {
                requestAnimationFrame(() => {
                    confidenceFill.style.transition = 'width 0.9s cubic-bezier(0.25, 0.8, 0.25, 1)';
                    confidenceFill.style.width      = `${res.confidence}%`;
                });
            });
        }

        if (treatmentValue) {
            treatmentValue.innerText = res.treatment || 'No treatment data available.';
        }

        if (topPredictionsList && res.top_predictions && res.top_predictions.length > 0) {
            topPredictionsList.innerHTML = '';
            res.top_predictions.forEach((p, idx) => {
                const div = document.createElement('div');
                div.className = 'top-pred-item';
                const medals = ['🥇', '🥈', '🥉'];
                const medal  = medals[idx] || `#${idx + 1}`;
                div.innerHTML = `
                    <span>${medal} <strong>${p.crop}</strong> — ${p.disease}
                        <span class="badge ${p.status === 'Healthy' ? 'badge-healthy' : 'badge-infected'}"
                              style="margin-left:8px;">${p.status}</span>
                    </span>
                    <span style="color:#16a34a; font-weight:700; font-size:15px;">${p.confidence}%</span>
                `;
                topPredictionsList.appendChild(div);
            });
            if (topPredictionsCard) topPredictionsCard.classList.remove('hidden');
        }

        if (resultSection) {
            resultSection.classList.remove('hidden');
            setTimeout(() => {
                resultSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }, 150);
        }

        const toastType = res.status === 'Healthy' ? 'success' : 'error';
        const toastMsg  = res.status === 'Healthy'
            ? `✅ Healthy leaf detected (${res.confidence}% confidence)`
            : `⚠️ ${res.disease} detected in ${res.crop} (${res.confidence}% confidence)`;
        showToast(toastMsg, toastType, 5000);
    }
}

// ============================================================
// 6. CONTACT FORM HANDLER
// ============================================================

function initContactForm() {
    const contactForm = document.getElementById('contactForm');
    if (!contactForm) return;

    contactForm.onsubmit = (e) => {
        e.preventDefault();

        const submitBtn  = document.getElementById('submitBtn');
        const successMsg = document.getElementById('formSuccessMsg');
        const errorMsg   = document.getElementById('formErrorMsg');

        const name    = (document.getElementById('userName')?.value  || '').trim();
        const email   = (document.getElementById('userEmail')?.value || '').trim();
        const message = (document.getElementById('userMsg')?.value   || '').trim();

        if (!name || !email || !message) {
            showToast('Please fill in all fields before submitting.', 'error');
            return;
        }

        const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
        if (!emailRegex.test(email)) {
            showToast('Please enter a valid email address.', 'error');
            return;
        }

        if (submitBtn) {
            submitBtn.disabled = true;
            submitBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Dispatching...';
        }
        if (errorMsg) errorMsg.style.display = 'none';

        fetch(`${API_BASE}/api/contact`, {
            method  : 'POST',
            headers : { 'Content-Type': 'application/json' },
            body    : JSON.stringify({ name, email, message })
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                contactForm.style.display = 'none';
                if (successMsg) successMsg.style.display = 'block';
                if (errorMsg)   errorMsg.style.display   = 'none';
                showToast('Message sent successfully!', 'success', 5000);
            } else {
                if (errorMsg) {
                    errorMsg.style.display = 'block';
                    errorMsg.innerHTML = `<i class="fas fa-exclamation-circle"></i> ${data.error || 'Could not dispatch message. Please try again.'}`;
                }
                if (submitBtn) {
                    submitBtn.disabled = false;
                    submitBtn.innerHTML = '<i class="fas fa-paper-plane"></i> Dispatch Message';
                }
                showToast(data.error || 'Something went wrong. Please try again.', 'error');
            }
        })
        .catch(err => {
            console.error('Contact form error:', err);
            if (errorMsg) {
                errorMsg.style.display = 'block';
                errorMsg.innerHTML = '<i class="fas fa-exclamation-circle"></i> Network error. Please check server connection and try again.';
            }
            if (submitBtn) {
                submitBtn.disabled = false;
                submitBtn.innerHTML = '<i class="fas fa-paper-plane"></i> Dispatch Message';
            }
            showToast('Network error. Is the Flask server running?', 'error', 5000);
        });
    };
}

// ============================================================
// 7. DASHBOARD STATS
// ============================================================

function loadDashboardStats() {
    fetch(`${API_BASE}/api/stats`)
        .then(res => res.json())
        .then(data => {
            if (data.success && data.stats) {
                const panels = document.querySelectorAll('.metrics-panel .metric-item');
                if (panels && panels[2]) {
                    const numEl = panels[2].querySelector('.metric-number');
                    if (numEl) {
                        numEl.innerText = Number(data.stats.total_scans).toLocaleString() + '+';
                    }
                }
            }
        })
        .catch(() => {});
}
