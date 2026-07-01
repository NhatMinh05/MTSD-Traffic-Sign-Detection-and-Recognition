document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements - Sidebar Panel
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('file-input');
    const browseBtn = document.getElementById('browse-btn');
    const fileInfo = document.getElementById('file-info');
    const fileName = document.getElementById('file-name');
    const clearFileBtn = document.getElementById('clear-file-btn');
    
    // Sliders & Toggles
    const sahiToggle = document.getElementById('sahi-toggle');
    const overlapGroup = document.getElementById('overlap-group');
    const confSlider = document.getElementById('conf-slider');
    const confVal = document.getElementById('conf-val');
    const overlapSlider = document.getElementById('overlap-slider');
    const overlapVal = document.getElementById('overlap-val');
    const modelSelect = document.getElementById('model-select');
    const ocrToggle = document.getElementById('ocr-toggle');
    
    // Action Panel
    const processBtn = document.getElementById('process-btn');
    const progressContainer = document.getElementById('progress-container');
    const progressBar = document.getElementById('progress-bar');
    const progressPercent = document.getElementById('progress-percent');
    
    // Workspace Viewports
    const inputViewport = document.getElementById('input-viewport');
    const outputViewport = document.getElementById('output-viewport');
    
    const inputImg = document.getElementById('input-img');
    const inputVideo = document.getElementById('input-video');
    const outputImg = document.getElementById('output-img');
    const outputVideo = document.getElementById('output-video');
    
    // Stats board
    const statCount = document.getElementById('stat-count');
    const statTime = document.getElementById('stat-time');
    const statEngine = document.getElementById('stat-engine');
    
    // Action / Download Panel
    const actionPanel = document.getElementById('action-panel');
    const downloadBtn = document.getElementById('download-btn');
    
    // Detection Logs Table Elements
    const detectionsTbody = document.getElementById('detections-tbody');
    const tableCount = document.getElementById('table-count');
    
    // Application State Variables
    let selectedFile = null;
    let isVideo = false;
    let progressPollInterval = null;
    let resultDownloadUrl = null;

    // ==========================================================================
    // 1. PARAMETERS SETTINGS LISTENERS
    // ==========================================================================
    sahiToggle.addEventListener('change', (e) => {
        if (e.target.checked) {
            overlapGroup.style.opacity = '1';
            overlapGroup.style.pointerEvents = 'auto';
        } else {
            overlapGroup.style.opacity = '0.5';
            overlapGroup.style.pointerEvents = 'none';
        }
        updateEngineStatus();
    });

    modelSelect.addEventListener('change', () => {
        updateEngineStatus();
    });

    function updateEngineStatus() {
        const modelNameMap = {
            "yolov11n": "YOLOv11",
            "yolov10s": "YOLOv10s",
            "yolov8n": "YOLOv8"
        };
        const baseModel = modelNameMap[modelSelect.value] || "YOLO";
        if (sahiToggle.checked) {
            statEngine.textContent = `${baseModel} + SAHI`;
        } else {
            statEngine.textContent = baseModel;
        }
    }

    confSlider.addEventListener('input', (e) => {
        confVal.textContent = parseFloat(e.target.value).toFixed(2);
    });

    overlapSlider.addEventListener('input', (e) => {
        overlapVal.textContent = parseFloat(e.target.value).toFixed(2);
    });

    // ==========================================================================
    // 2. FILE UPLOAD AND DRAG-AND-DROP MECHANICS
    // ==========================================================================
    browseBtn.addEventListener('click', () => fileInput.click());
    
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileSelection(e.target.files[0]);
        }
    });

    ['dragenter', 'dragover'].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropzone.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropzone.classList.remove('dragover');
        }, false);
    });

    dropzone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            handleFileSelection(files[0]);
        }
    });

    function handleFileSelection(file) {
        selectedFile = file;
        isVideo = file.type.startsWith('video/');
        
        fileName.textContent = file.name;
        fileInfo.classList.remove('hidden');
        dropzone.classList.add('hidden');
        processBtn.disabled = false;
        
        const fileUrl = URL.createObjectURL(file);
        resetViewports();
        clearTableLogs();
        
        if (isVideo) {
            inputVideo.src = fileUrl;
            inputVideo.classList.remove('hidden');
            inputViewport.querySelector('.viewport-placeholder').classList.add('hidden');
        } else {
            inputImg.src = fileUrl;
            inputImg.classList.remove('hidden');
            inputViewport.querySelector('.viewport-placeholder').classList.add('hidden');
        }
    }

    clearFileBtn.addEventListener('click', () => {
        selectedFile = null;
        fileInput.value = '';
        fileInfo.classList.add('hidden');
        dropzone.classList.remove('hidden');
        processBtn.disabled = true;
        resetViewports();
        resetStats();
        actionPanel.classList.add('hidden');
        clearTableLogs();
    });

    function resetViewports() {
        // Clear URLs and hide elements
        inputImg.src = '';
        inputImg.classList.add('hidden');
        inputVideo.src = '';
        inputVideo.classList.add('hidden');
        
        outputImg.src = '';
        outputImg.classList.add('hidden');
        outputVideo.src = '';
        outputVideo.classList.add('hidden');
        
        // Show placeholders
        inputViewport.querySelector('.viewport-placeholder').classList.remove('hidden');
        restoreOutputPlaceholder();
        
        // Hide progress
        progressContainer.classList.add('hidden');
        progressBar.style.width = '0%';
        progressPercent.textContent = '0%';
    }
    
    function resetStats() {
        statCount.textContent = '-';
        statTime.textContent = '-';
    }

    // ==========================================================================
    // 3. UPLOAD MODE - STANDARD IMAGE & VIDEO PIPELINES
    // ==========================================================================
    processBtn.addEventListener('click', () => {
        if (!selectedFile) return;
        
        setUILocked(true);
        resetStats();
        actionPanel.classList.add('hidden');
        clearTableLogs();
        
        const formData = new FormData();
        formData.append('file', selectedFile);
        formData.append('sahi', sahiToggle.checked);
        formData.append('conf_threshold', parseFloat(confSlider.value));
        formData.append('overlap_ratio', parseFloat(overlapSlider.value));
        formData.append('model_name', modelSelect.value);
        formData.append('ocr_enabled', ocrToggle.checked);
        
        if (isVideo) {
            startVideoPipeline(formData);
        } else {
            startImagePipeline(formData);
        }
    });

    function setUILocked(locked) {
        processBtn.disabled = locked;
        confSlider.disabled = locked;
        overlapSlider.disabled = locked;
        sahiToggle.disabled = locked;
        clearFileBtn.disabled = locked;
        browseBtn.disabled = locked;
        if (locked) {
            processBtn.innerHTML = `<i class="ph ph-circle-notch spinner-icon"></i> Analyzing...`;
        } else {
            processBtn.innerHTML = `<i class="ph ph-play-circle"></i> Run Pipeline`;
        }
    }

    function startImagePipeline(formData) {
        const outputPlaceholder = outputViewport.querySelector('.viewport-placeholder');
        outputPlaceholder.innerHTML = `
            <i class="ph ph-circle-notch placeholder-icon spinner-icon"></i>
            <p>Running detection and Florence-2 OCR...</p>
        `;
        
        fetch('/process-image', {
            method: 'POST',
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                outputImg.src = data.result_url;
                outputImg.classList.remove('hidden');
                outputPlaceholder.classList.add('hidden');
                
                statCount.textContent = data.detections.length;
                statTime.textContent = `${(data.processing_time * 1000).toFixed(0)} ms`;
                
                updateDetectionsTable(data.detections);
                
                resultDownloadUrl = data.result_url;
                actionPanel.classList.remove('hidden');
            } else {
                alert(`Error processing image: ${data.error}`);
                restoreOutputPlaceholder();
            }
        })
        .catch(err => {
            console.error(err);
            alert('Failed to connect to FastAPI backend server.');
            restoreOutputPlaceholder();
        })
        .finally(() => {
            setUILocked(false);
        });
    }

    function startVideoPipeline(formData) {
        progressContainer.classList.remove('hidden');
        progressBar.style.width = '0%';
        progressPercent.textContent = '0%';
        
        const outputPlaceholder = outputViewport.querySelector('.viewport-placeholder');
        outputPlaceholder.innerHTML = `
            <i class="ph ph-spinner-gap placeholder-icon spinner-icon"></i>
            <p>Queueing video pipeline task...</p>
        `;

        fetch('/process-video', {
            method: 'POST',
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                const taskId = data.task_id;
                pollVideoProgress(taskId);
            } else {
                alert(`Error starting video process: ${data.error}`);
                setUILocked(false);
                restoreOutputPlaceholder();
            }
        })
        .catch(err => {
            console.error(err);
            alert('Failed to connect to FastAPI backend server.');
            setUILocked(false);
            restoreOutputPlaceholder();
        });
    }

    function pollVideoProgress(taskId) {
        const outputPlaceholder = outputViewport.querySelector('.viewport-placeholder');
        outputPlaceholder.innerHTML = `
            <i class="ph ph-film-reels placeholder-icon spinner-icon"></i>
            <p>Processing video frames on server...</p>
        `;

        progressPollInterval = setInterval(() => {
            fetch(`/video-progress/${taskId}`)
            .then(res => res.json())
            .then(data => {
                if (data.status === 'processing') {
                    const pct = data.progress;
                    progressBar.style.width = `${pct}%`;
                    progressPercent.textContent = `${pct}%`;
                } else if (data.status === 'completed') {
                    clearInterval(progressPollInterval);
                    progressBar.style.width = '100%';
                    progressPercent.textContent = '100%';
                    
                    outputVideo.src = data.result_url + '?t=' + Date.now();
                    outputVideo.classList.remove('hidden');
                    outputPlaceholder.classList.add('hidden');
                    
                    statCount.textContent = data.detections_count;
                    statTime.textContent = `${data.processing_time.toFixed(1)} s`;
                    
                    // Hiển thị danh sách các biển báo độc nhất phát hiện được trong video
                    if (data.unique_detections && data.unique_detections.length > 0) {
                        updateDetectionsTable(data.unique_detections);
                    } else {
                        clearTableLogs();
                    }
                    
                    resultDownloadUrl = data.result_url;
                    actionPanel.classList.remove('hidden');
                    
                    progressContainer.classList.add('hidden');
                    setUILocked(false);
                } else if (data.status === 'failed') {
                    clearInterval(progressPollInterval);
                    alert(`Video processing failed: ${data.error}`);
                    progressContainer.classList.add('hidden');
                    setUILocked(false);
                    restoreOutputPlaceholder();
                }
            })
            .catch(err => {
                console.error(err);
                clearInterval(progressPollInterval);
                alert('Connection to server lost during video tracking.');
                progressContainer.classList.add('hidden');
                setUILocked(false);
                restoreOutputPlaceholder();
            });
        }, 1000);
    }

    function restoreOutputPlaceholder() {
        const outputPlaceholder = outputViewport.querySelector('.viewport-placeholder');
        outputPlaceholder.innerHTML = `
            <i class="ph ph-scan placeholder-icon"></i>
            <p>Results will be overlayed here after execution</p>
        `;
        outputPlaceholder.classList.remove('hidden');
    }

    // ==========================================================================
    // 4. DETECTION LOGS TABLE AND DOWNLOAD MECHANICS
    // ==========================================================================
    function updateDetectionsTable(detections) {
        if (!detections || detections.length === 0) {
            clearTableLogs();
            return;
        }
        
        tableCount.textContent = `${detections.length} biển báo`;
        
        // Từ điển dịch nghĩa biển báo sang tiếng Việt
        const categoriesVi = {
            'regulatory': 'Biển báo cấm / Hiệu lệnh',
            'warning': 'Biển cảnh báo nguy hiểm',
            'information': 'Biển chỉ dẫn thông tin',
            'complementary': 'Biển phụ',
            'other-sign': 'Biển chỉ dẫn lớn'
        };
        
        const translations = {
            'maximum speed limit 15': 'Hạn chế tốc độ tối đa 15km/h',
            'maximum speed limit 20': 'Hạn chế tốc độ tối đa 20km/h',
            'maximum speed limit 25': 'Hạn chế tốc độ tối đa 25km/h',
            'maximum speed limit 30': 'Hạn chế tốc độ tối đa 30km/h',
            'maximum speed limit 35': 'Hạn chế tốc độ tối đa 35km/h',
            'maximum speed limit 40': 'Hạn chế tốc độ tối đa 40km/h',
            'maximum speed limit 45': 'Hạn chế tốc độ tối đa 45km/h',
            'maximum speed limit 50': 'Hạn chế tốc độ tối đa 50km/h',
            'maximum speed limit 55': 'Hạn chế tốc độ tối đa 55km/h',
            'maximum speed limit 60': 'Hạn chế tốc độ tối đa 60km/h',
            'maximum speed limit 70': 'Hạn chế tốc độ tối đa 70km/h',
            'maximum speed limit 75': 'Hạn chế tốc độ tối đa 75km/h',
            'maximum speed limit 80': 'Hạn chế tốc độ tối đa 80km/h',
            'maximum speed limit 100': 'Hạn chế tốc độ tối đa 100km/h',
            'minimum speed 40': 'Tốc độ tối thiểu cho phép 40km/h',
            'no entry': 'Đường cấm (Cấm đi ngược chiều)',
            'no parking': 'Cấm đỗ xe',
            'no stopping': 'Cấm dừng và đỗ xe',
            'stop': 'Dừng lại (STOP)',
            'yield': 'Giao nhau với đường ưu tiên (Nhường đường)',
            'pedestrians crossing': 'Đường người đi bộ sang ngang',
            'children': 'Trẻ em đi ngang qua',
            'road bump': 'Đường có gồ giảm tốc',
            'other sign': 'Biển báo chỉ dẫn hướng đi/địa lý',
            'keep left': 'Đi theo hướng bên trái',
            'keep right': 'Đi theo hướng bên phải',
            'one direction left': 'Đường một chiều rẽ trái',
            'one direction right': 'Đường một chiều rẽ phải',
            'turn left': 'Cấm rẽ trái',
            'turn right': 'Cấm rẽ phải',
            'no motor vehicles': 'Cấm xe cơ giới',
            'no vehicles': 'Đường cấm tất cả phương tiện',
            'no overtaking': 'Cấm vượt',
            'roundabout': 'Giao lộ vòng xuyến',
            'priority route': 'Đường ưu tiên'
        };
        
        let html = '';
        detections.forEach(det => {
            const label = det.class_name;
            const conf = det.confidence;
            const ocr = det.ocr_text || '—';
            
            // Trích xuất nhóm biển và tên biển từ Class ID
            const parts = label.split('--');
            const category = parts[0] || 'Unknown';
            const cleanName = parts[1] ? parts[1].replace(/-/g, ' ') : label;
            
            // Dịch nghĩa tiếng Việt
            const categoryVi = categoriesVi[category.toLowerCase()] || category;
            let nameVi = translations[cleanName.toLowerCase()] || cleanName;
            
            // Định dạng hiển thị kèm số lượng (nếu là video)
            if (det.count) {
                nameVi += ` <span class="badge">x${det.count}</span>`;
            }
            
            html += `
                <tr>
                    <td class="class-cell">${nameVi}</td>
                    <td>${categoryVi}</td>
                    <td class="conf-cell">${(conf * 100).toFixed(1)}%</td>
                    <td class="ocr-cell">${ocr}</td>
                </tr>
            `;
        });
        
        detectionsTbody.innerHTML = html;
    }

    function clearTableLogs() {
        tableCount.textContent = '0 signs';
        detectionsTbody.innerHTML = `
            <tr class="empty-row">
                <td colspan="4">No traffic signs detected yet. Run the pipeline to display logs.</td>
            </tr>
        `;
    }

    downloadBtn.addEventListener('click', () => {
        if (!resultDownloadUrl) return;
        
        const a = document.createElement('a');
        a.href = resultDownloadUrl;
        if (resultDownloadUrl.startsWith('data:')) {
            a.download = 'processed_image.png';
        } else {
            a.download = resultDownloadUrl.split('/').pop().split('?')[0];
        }
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
    });
});
