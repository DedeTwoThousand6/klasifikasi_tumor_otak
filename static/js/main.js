document.addEventListener('DOMContentLoaded', () => {
    // Initialize Particles (Neural Network Background)
    if (typeof particlesJS !== 'undefined') {
        particlesJS("tsparticles", {
            "particles": {
                "number": { "value": 150, "density": { "enable": true, "value_area": 800 } },
                "color": { "value": "#0284c7" },
                "shape": { "type": "circle" },
                "opacity": { "value": 0.6, "random": false },
                "size": { "value": 3, "random": true },
                "line_linked": { "enable": true, "distance": 150, "color": "#0284c7", "opacity": 0.4, "width": 1.5 },
                "move": { "enable": true, "speed": 1.5, "direction": "none", "random": false, "straight": false, "out_mode": "out", "bounce": false }
            },
            "interactivity": {
                "detect_on": "canvas",
                "events": {
                    "onhover": { "enable": true, "mode": "grab" },
                    "onclick": { "enable": false },
                    "resize": true
                },
                "modes": {
                    "grab": { "distance": 180, "line_linked": { "opacity": 0.7 } }
                }
            },
            "retina_detect": true
        });
    }

    // Views
    const viewUpload = document.getElementById('view-upload');
    const viewAnalysis = document.getElementById('view-analysis');
    
    // Upload Elements
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    
    // Preview & Scan Elements
    const targetImage = document.getElementById('target-image');
    const preScanActions = document.getElementById('pre-scan-actions');
    const btnChange = document.getElementById('btn-change');
    const btnStartScan = document.getElementById('btn-start-scan');
    const scannerOverlay = document.getElementById('scanner-overlay');
    
    // Results Elements
    const resultPanel = document.getElementById('result-panel');
    const tumorName = document.getElementById('tumor-name');
    const confidenceValue = document.getElementById('confidence-value');
    const confidenceBar = document.getElementById('confidence-bar');
    const tumorDescription = document.getElementById('tumor-description');
    const tumorRecommendation = document.getElementById('tumor-recommendation');
    const statusBadge = document.getElementById('status-badge');
    const btnReset = document.getElementById('btn-reset');

    let currentFile = null;

    // --- Drag & Drop ---
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        
        if (e.dataTransfer.files.length) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    // --- File Input ---
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length) {
            handleFile(e.target.files[0]);
        }
    });

    // --- Actions ---
    btnChange.addEventListener('click', () => {
        fileInput.click();
    });

    btnReset.addEventListener('click', () => {
        resetApp();
    });

    btnStartScan.addEventListener('click', () => {
        if (!currentFile) return;
        startScanProcess(currentFile);
    });

    // --- Core Logic ---
    function handleFile(file) {
        const validTypes = ['image/jpeg', 'image/png', 'image/jpg'];
        if (!validTypes.includes(file.type)) {
            alert('Format gambar tidak valid. Gunakan JPG atau PNG.');
            return;
        }

        currentFile = file;
        
        // Show Image Preview
        const reader = new FileReader();
        reader.onload = (e) => {
            targetImage.src = e.target.result;
            
            // Switch view
            viewUpload.classList.add('hidden');
            viewAnalysis.classList.remove('hidden');
            
            // Reset grid
            resultPanel.classList.add('hidden');
            preScanActions.classList.remove('hidden');
            scannerOverlay.classList.add('hidden');
        };
        reader.readAsDataURL(file);
    }

    async function startScanProcess(file) {
        // Start scanner animation
        preScanActions.classList.add('hidden');
        scannerOverlay.classList.remove('hidden');
        document.body.classList.add('scanning');

        const formData = new FormData();
        formData.append('file', file);

        try {
            // Artificial delay to show off the cool scanning animation for at least 2 seconds
            const minDelay = new Promise(resolve => setTimeout(resolve, 2000));
            const fetchReq = fetch('/predict', {
                method: 'POST',
                body: formData
            });

            // Wait for both fetch and minimum delay
            const [response] = await Promise.all([fetchReq, minDelay]);
            const data = await response.json();

            if (response.ok && data.success) {
                showResults(data.result);
            } else {
                throw new Error(data.error || 'Terjadi kesalahan pada server.');
            }
        } catch (error) {
            alert(error.message);
            resetApp();
        } finally {
            // Stop scanner animation
            scannerOverlay.classList.add('hidden');
            document.body.classList.remove('scanning');
        }
    }

    function showResults(result) {
        const info = result.info;
        const themeColor = info.color || '#0ea5e9';
        
        // Populate
        tumorName.textContent = info.label;
        tumorName.style.background = `linear-gradient(90deg, ${themeColor}, #06b6d4)`;
        tumorName.style.webkitBackgroundClip = 'text';
        tumorName.style.webkitTextFillColor = 'transparent';
        
        tumorDescription.textContent = info.description;
        tumorRecommendation.textContent = info.recommendation;
        
        confidenceValue.textContent = `${result.confidence.toFixed(2)}%`;
        
        // Show panel
        resultPanel.classList.remove('hidden');
        
        // Trigger progress bar animation
        confidenceBar.style.width = '0%';
        confidenceBar.style.background = `linear-gradient(90deg, ${themeColor}, #06b6d4, #10b981)`;
        
        setTimeout(() => {
            confidenceBar.style.width = `${result.confidence}%`;
        }, 100);

        // Update badge color based on diagnosis
        if(info.label === "Tidak Ada Tumor") {
            statusBadge.style.background = 'rgba(16, 185, 129, 0.1)';
            statusBadge.style.color = '#059669';
            statusBadge.style.borderColor = 'rgba(16, 185, 129, 0.3)';
            statusBadge.innerHTML = '<i class="fa-solid fa-check-circle"></i> Normal (Sehat)';
        } else {
            statusBadge.style.background = 'rgba(239, 68, 68, 0.1)';
            statusBadge.style.color = '#dc2626';
            statusBadge.style.borderColor = 'rgba(239, 68, 68, 0.3)';
            statusBadge.innerHTML = '<i class="fa-solid fa-triangle-exclamation"></i> Terdeteksi Tumor';
        }
    }

    function resetApp() {
        currentFile = null;
        fileInput.value = '';
        
        viewAnalysis.classList.add('hidden');
        viewUpload.classList.remove('hidden');
        resultPanel.classList.add('hidden');
    }
});
