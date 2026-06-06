/* ════════════════════════════════════════════════════════
   AgriSense — Main JavaScript
   Handles: drag-drop upload, AJAX prediction,
            result display, confidence ring animation,
            scroll-reveal animations
   ════════════════════════════════════════════════════════ */

document.addEventListener("DOMContentLoaded", () => {

  /* ── Element References ──────────────────────────────── */
  const dropZone       = document.getElementById("dropZone");
  const fileInput      = document.getElementById("fileInput");
  const browseBtn      = document.getElementById("browseBtn");
  const previewZone    = document.getElementById("previewZone");
  const previewImg     = document.getElementById("previewImg");
  const analyzeBtn     = document.getElementById("analyzeBtn");
  const resetBtn       = document.getElementById("resetBtn");
  const loadingOverlay = document.getElementById("loadingOverlay");
  const resultsSection = document.getElementById("resultsSection");

  // Result display elements
  const resultBadge     = document.getElementById("resultBadge");
  const resultPlant     = document.getElementById("resultPlant");
  const resultCondition = document.getElementById("resultCondition");
  const origImg         = document.getElementById("origImg");
  const heatmapImg      = document.getElementById("heatmapImg");
  const ringFill        = document.getElementById("ringFill");
  const ringLabel       = document.getElementById("ringLabel");
  const analyzeAnotherBtn = document.getElementById("analyzeAnotherBtn");

  let selectedFile = null;

  /* ── Drag & Drop ─────────────────────────────────────── */
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });

  dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("drag-over");
  });

  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith("image/")) {
      handleFile(file);
    } else {
      showToast("Please drop a valid image file (JPG, PNG, WEBP).");
    }
  });

  /* ── Browse Click ────────────────────────────────────── */
  browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });

  dropZone.addEventListener("click", () => fileInput.click());

  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) {
      handleFile(fileInput.files[0]);
    }
  });

  /* ── Handle File Selection ───────────────────────────── */
  function handleFile(file) {
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      dropZone.style.display = "none";
      previewZone.style.display = "block";
      // Hide previous results
      resultsSection.style.display = "none";
      loadingOverlay.style.display = "none";
    };
    reader.readAsDataURL(file);
  }

  /* ── Reset / Change Photo ────────────────────────────── */
  resetBtn.addEventListener("click", () => {
    resetUI();
  });

  analyzeAnotherBtn.addEventListener("click", () => {
    resetUI();
    document.getElementById("analyzer").scrollIntoView({ behavior: "smooth" });
  });

  function resetUI() {
    selectedFile = null;
    fileInput.value = "";
    previewImg.src = "";
    previewZone.style.display = "none";
    dropZone.style.display = "block";
    resultsSection.style.display = "none";
    loadingOverlay.style.display = "none";
    setConfidenceRing(0);
  }

  /* ── Analyze Button ──────────────────────────────────── */
  analyzeBtn.addEventListener("click", () => {
    if (!selectedFile) return;

    // Show loading
    previewZone.style.display = "none";
    loadingOverlay.style.display = "block";
    resultsSection.style.display = "none";

    const formData = new FormData();
    formData.append("image", selectedFile);

    fetch("/predict", {
      method: "POST",
      body: formData,
    })
      .then((res) => res.json())
      .then((data) => {
        loadingOverlay.style.display = "none";

        if (data.error) {
          showToast("Error: " + data.error);
          previewZone.style.display = "block";
          return;
        }

        displayResults(data);
      })
      .catch((err) => {
        loadingOverlay.style.display = "none";
        previewZone.style.display = "block";
        showToast("Network error. Please try again.");
        console.error(err);
      });
  });

  /* ── Display Results ─────────────────────────────────── */
  function displayResults(data) {
    // Badge
    if (data.is_healthy) {
      resultBadge.textContent = "✅ Healthy Plant";
      resultBadge.className = "result-badge badge-healthy";
    } else {
      resultBadge.textContent = "⚠️ Disease Detected";
      resultBadge.className = "result-badge badge-diseased";
    }

    resultPlant.textContent = data.plant;
    resultCondition.textContent = data.condition;

    // Images
    origImg.src = data.orig_url + "?t=" + Date.now();
    heatmapImg.src = data.heatmap_url + "?t=" + Date.now();

    // Confidence ring
    resultsSection.style.display = "block";
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });

    // Animate ring after a short delay
    setTimeout(() => setConfidenceRing(data.confidence), 200);
  }

  /* ── Confidence Ring Animator ────────────────────────── */
  function setConfidenceRing(pct) {
    const circumference = 213.6; // 2π × r = 2π × 34
    const offset = circumference - (pct / 100) * circumference;
    ringFill.style.strokeDashoffset = offset;
    ringLabel.textContent = Math.round(pct) + "%";

    // Colour by confidence
    if (pct >= 75) {
      ringFill.style.stroke = "var(--accent)";
    } else if (pct >= 50) {
      ringFill.style.stroke = "#ffd23e";
    } else {
      ringFill.style.stroke = "#ff6060";
    }
  }

  /* ── Toast Notification ──────────────────────────────── */
  function showToast(msg) {
    let toast = document.getElementById("agri-toast");
    if (!toast) {
      toast = document.createElement("div");
      toast.id = "agri-toast";
      Object.assign(toast.style, {
        position: "fixed",
        bottom: "32px",
        left: "50%",
        transform: "translateX(-50%) translateY(20px)",
        background: "rgba(255,80,80,0.18)",
        border: "1px solid rgba(255,80,80,0.4)",
        color: "#ffaaaa",
        backdropFilter: "blur(16px)",
        padding: "12px 24px",
        borderRadius: "99px",
        fontSize: "0.9rem",
        fontWeight: "600",
        fontFamily: "var(--font)",
        zIndex: "9999",
        opacity: "0",
        transition: "opacity 0.3s ease, transform 0.3s ease",
        pointerEvents: "none",
      });
      document.body.appendChild(toast);
    }
    toast.textContent = msg;
    toast.style.opacity = "1";
    toast.style.transform = "translateX(-50%) translateY(0)";
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transform = "translateX(-50%) translateY(20px)";
    }, 3500);
  }

  /* ── Scroll-Reveal Observer ──────────────────────────── */
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("visible");
        }
      });
    },
    { threshold: 0.12 }
  );

  document.querySelectorAll(".step-card, .plant-chip, .disease-tag, .img-card").forEach((el) => {
    el.classList.add("reveal");
    observer.observe(el);
  });

  /* ── Navbar Scroll Opacity ───────────────────────────── */
  const navbar = document.getElementById("navbar");
  window.addEventListener("scroll", () => {
    if (window.scrollY > 60) {
      navbar.style.background = "rgba(8,15,9,0.92)";
    } else {
      navbar.style.background = "rgba(8,15,9,0.75)";
    }
  });

});
