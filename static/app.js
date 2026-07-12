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
    const stopBtn = document.getElementById('stop-btn');
    const progressContainer = document.getElementById('progress-container');
    const progressBar = document.getElementById('progress-bar');
    const progressPercent = document.getElementById('progress-percent');
    const progressLabel = document.getElementById('progress-label');
    
    // Workspace Viewports
    const inputViewport = document.getElementById('input-viewport');
    const outputViewport = document.getElementById('output-viewport');
    
    const inputImg = document.getElementById('input-img');
    const inputVideo = document.getElementById('input-video');
    const outputImg = document.getElementById('output-img');
    const outputVideo = document.getElementById('output-video');
    const streamFrame = document.getElementById('stream-frame');
    const streamStatus = document.getElementById('stream-status');
    
    // Stats board
    const statCount = document.getElementById('stat-count');
    const statTime = document.getElementById('stat-time');
    const statEngine = document.getElementById('stat-engine');
    const statFps = document.getElementById('stat-fps');
    
    // Action / Download Panel
    const actionPanel = document.getElementById('action-panel');
    const downloadBtn = document.getElementById('download-btn');
    
    // Detection Logs Table Elements
    const detectionsTbody = document.getElementById('detections-tbody');
    const tableCount = document.getElementById('table-count');
    
    // Application State Variables
    let selectedFile = null;
    let isVideo = false;
    let resultDownloadUrl = null;
    let activeWebSocket = null;
    let streamRunning = false;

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
            "yolov11n_vietnam": "Yolo v11 vn",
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
        cleanupStream();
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
        inputImg.src = '';
        inputImg.classList.add('hidden');
        inputVideo.src = '';
        inputVideo.classList.add('hidden');
        
        outputImg.src = '';
        outputImg.classList.add('hidden');
        outputVideo.src = '';
        outputVideo.classList.add('hidden');
        streamFrame.src = '';
        streamFrame.classList.add('hidden');
        streamStatus.classList.add('hidden');
        
        inputViewport.querySelector('.viewport-placeholder').classList.remove('hidden');
        restoreOutputPlaceholder();
        
        progressContainer.classList.add('hidden');
        progressBar.style.width = '0%';
        progressPercent.textContent = '0%';
    }
    
    function resetStats() {
        statCount.textContent = '-';
        statTime.textContent = '-';
        statFps.textContent = '-';
    }

    // ==========================================================================
    // 3. PROCESS PIPELINE - IMAGE & VIDEO
    // ==========================================================================
    processBtn.addEventListener('click', () => {
        if (!selectedFile) return;
        
        setUILocked(true);
        resetStats();
        actionPanel.classList.add('hidden');
        clearTableLogs();
        
        if (isVideo) {
            startVideoStream();
        } else {
            const formData = new FormData();
            formData.append('file', selectedFile);
            formData.append('sahi', sahiToggle.checked);
            formData.append('conf_threshold', parseFloat(confSlider.value));
            formData.append('overlap_ratio', parseFloat(overlapSlider.value));
            formData.append('model_name', modelSelect.value);
            formData.append('ocr_enabled', ocrToggle.checked);
            startImagePipeline(formData);
        }
    });

    // Stop button handler
    stopBtn.addEventListener('click', () => {
        if (activeWebSocket && streamRunning) {
            activeWebSocket.send(JSON.stringify({ action: 'stop' }));
            streamRunning = false;
            stopBtn.classList.add('hidden');
        }
    });

    function setUILocked(locked) {
        processBtn.disabled = locked;
        confSlider.disabled = locked;
        overlapSlider.disabled = locked;
        sahiToggle.disabled = locked;
        modelSelect.disabled = locked;
        clearFileBtn.disabled = locked;
        browseBtn.disabled = locked;
        if (locked) {
            processBtn.innerHTML = `<i class="ph ph-circle-notch spinner-icon"></i> Analyzing...`;
        } else {
            processBtn.innerHTML = `<i class="ph ph-play-circle"></i> Run Pipeline`;
        }
    }

    // ==========================================================================
    // 3a. IMAGE PIPELINE
    // ==========================================================================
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

    // ==========================================================================
    // 3b. VIDEO STREAMING (WebSocket Real-time)
    // ==========================================================================
    async function startVideoStream() {
        const outputPlaceholder = outputViewport.querySelector('.viewport-placeholder');
        outputPlaceholder.innerHTML = `
            <i class="ph ph-spinner-gap placeholder-icon spinner-icon"></i>
            <p>Uploading video to server...</p>
        `;

        // Show progress bar
        progressContainer.classList.remove('hidden');
        progressBar.style.width = '0%';
        progressPercent.textContent = 'Uploading...';
        progressLabel.textContent = 'Uploading video...';

        try {
            // Step 1: Upload video
            const formData = new FormData();
            formData.append('file', selectedFile);

            const uploadRes = await fetch('/upload-video-for-stream', {
                method: 'POST',
                body: formData
            });
            const uploadData = await uploadRes.json();

            if (!uploadData.success) {
                alert(`Upload failed: ${uploadData.error}`);
                setUILocked(false);
                restoreOutputPlaceholder();
                progressContainer.classList.add('hidden');
                return;
            }

            const taskId = uploadData.task_id;

            // Step 2: Open WebSocket
            const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            const wsParams = new URLSearchParams({
                model_name: modelSelect.value,
                conf_threshold: confSlider.value,
                sahi: sahiToggle.checked.toString(),
                overlap_ratio: overlapSlider.value,
                ocr: ocrToggle.checked.toString()
            });
            const wsUrl = `${wsProtocol}//${window.location.host}/ws/video-stream/${taskId}?${wsParams}`;

            cleanupStream();
            activeWebSocket = new WebSocket(wsUrl);
            streamRunning = true;
            
            // Show stop button
            stopBtn.classList.remove('hidden');

            // Accumulated unique detections for the table
            let uniqueDetectionsMap = {};
            let totalDetections = 0;

            activeWebSocket.onmessage = (event) => {
                const msg = JSON.parse(event.data);

                if (msg.type === 'info') {
                    progressLabel.textContent = `Streaming: ${msg.width}x${msg.height} @ ${msg.fps} FPS | Model: ${msg.model_name}`;
                    progressPercent.textContent = '0%';
                }
                else if (msg.type === 'frame') {
                    // Show stream frame
                    streamFrame.src = msg.image;
                    streamFrame.classList.remove('hidden');
                    outputPlaceholder.classList.add('hidden');
                    streamStatus.classList.remove('hidden');

                    // Update progress
                    const pct = Math.min(99, Math.round((msg.frame_idx / msg.total_frames) * 100));
                    progressBar.style.width = `${pct}%`;
                    progressPercent.textContent = `${pct}% (Frame ${msg.frame_idx}/${msg.total_frames})`;
                    progressLabel.textContent = 'Streaming real-time...';

                    // Update FPS
                    statFps.textContent = `${msg.fps}`;

                    // Accumulate detections
                    totalDetections += msg.detections.length;
                    statCount.textContent = totalDetections;

                    // Track unique detections
                    msg.detections.forEach(det => {
                        const key = det.class_name;
                        if (!uniqueDetectionsMap[key]) {
                            uniqueDetectionsMap[key] = {
                                class_name: det.class_name,
                                class_name_vi: det.class_name_vi || det.class_name,
                                confidence: det.confidence,
                                count: 1,
                                ocr_text: det.ocr_text || '—'
                            };
                        } else {
                            uniqueDetectionsMap[key].count++;
                            if (det.confidence > uniqueDetectionsMap[key].confidence) {
                                uniqueDetectionsMap[key].confidence = det.confidence;
                            }
                            if (det.ocr_text && det.ocr_text !== '—') {
                                uniqueDetectionsMap[key].ocr_text = det.ocr_text;
                            }
                        }
                    });

                    // Update table with current unique detections
                    updateStreamDetectionsTable(uniqueDetectionsMap);
                }
                else if (msg.type === 'complete') {
                    streamRunning = false;
                    stopBtn.classList.add('hidden');
                    streamStatus.classList.add('hidden');

                    progressBar.style.width = '100%';
                    progressPercent.textContent = '100%';
                    statTime.textContent = `${msg.processing_time} s`;
                    statCount.textContent = msg.total_detections;
                    statFps.textContent = '-';

                    // Update table with final unique detections from server
                    if (msg.unique_detections && msg.unique_detections.length > 0) {
                        updateDetectionsTableFromStream(msg.unique_detections);
                    }

                    // Set result download URL for the compiled video
                    if (msg.download_url) {
                        resultDownloadUrl = msg.download_url;
                    }

                    actionPanel.classList.remove('hidden');
                    setTimeout(() => {
                        progressContainer.classList.add('hidden');
                    }, 1500);

                    setUILocked(false);
                    cleanupStream();
                }
                else if (msg.type === 'error') {
                    alert(`Stream error: ${msg.message}`);
                    streamRunning = false;
                    stopBtn.classList.add('hidden');
                    streamStatus.classList.add('hidden');
                    progressContainer.classList.add('hidden');
                    setUILocked(false);
                    restoreOutputPlaceholder();
                    cleanupStream();
                }
            };

            activeWebSocket.onerror = (err) => {
                console.error('WebSocket error:', err);
                alert('WebSocket connection failed.');
                streamRunning = false;
                stopBtn.classList.add('hidden');
                streamStatus.classList.add('hidden');
                progressContainer.classList.add('hidden');
                setUILocked(false);
                restoreOutputPlaceholder();
            };

            activeWebSocket.onclose = () => {
                if (streamRunning) {
                    // Unexpected close
                    streamRunning = false;
                    stopBtn.classList.add('hidden');
                    streamStatus.classList.add('hidden');
                    setUILocked(false);
                }
            };

        } catch (err) {
            console.error('Video stream setup failed:', err);
            alert('Failed to start video stream.');
            setUILocked(false);
            restoreOutputPlaceholder();
            progressContainer.classList.add('hidden');
        }
    }

    function cleanupStream() {
        if (activeWebSocket) {
            try {
                activeWebSocket.close();
            } catch (e) {}
            activeWebSocket = null;
        }
        streamRunning = false;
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
    
    // Vietnam sign categories (for client-side categorization)
    const vietnamCategories = {
        'P': 'Biển báo cấm',
        'W': 'Biển cảnh báo nguy hiểm',
        'R': 'Biển hiệu lệnh',
        'S': 'Biển chỉ dẫn',
        'DP': 'Biển phụ'
    };

    // MTSD translations (for non-Vietnam models)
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

    function getVietnamCategory(className) {
        if (className.startsWith('DP-')) return vietnamCategories['DP'];
        const prefix = className.split('-')[0];
        return vietnamCategories[prefix] || 'Khác';
    }

    function updateDetectionsTable(detections) {
        if (!detections || detections.length === 0) {
            clearTableLogs();
            return;
        }
        
        const isVietnamModel = modelSelect.value === 'yolov11n_vietnam';
        tableCount.textContent = `${detections.length} biển báo`;
        
        let html = '';
        detections.forEach(det => {
            const label = det.class_name;
            const conf = det.confidence;
            const ocr = det.ocr_text || '—';
            
            let displayName, category;
            
            if (isVietnamModel) {
                displayName = det.class_name_vi || label;
                category = getVietnamCategory(label);
            } else {
                const parts = label.split('--');
                const catKey = parts[0] || 'Unknown';
                const cleanName = parts[1] ? parts[1].replace(/-/g, ' ') : label;
                category = categoriesVi[catKey.toLowerCase()] || catKey;
                displayName = translations[cleanName.toLowerCase()] || cleanName;
            }
            
            if (det.count) {
                displayName += ` <span class="badge">x${det.count}</span>`;
            }
            
            html += `
                <tr>
                    <td class="class-cell">${displayName}</td>
                    <td>${category}</td>
                    <td class="conf-cell">${(conf * 100).toFixed(1)}%</td>
                    <td class="ocr-cell">${ocr}</td>
                </tr>
            `;
        });
        
        detectionsTbody.innerHTML = html;
    }

    function updateStreamDetectionsTable(uniqueMap) {
        const entries = Object.values(uniqueMap);
        if (entries.length === 0) return;
        
        tableCount.textContent = `${entries.length} biển báo`;
        
        let html = '';
        entries.forEach(det => {
            const displayName = det.class_name_vi || det.class_name;
            const category = getVietnamCategory(det.class_name);
            const countBadge = det.count > 1 ? ` <span class="badge">x${det.count}</span>` : '';
            const ocr = det.ocr_text || '—';
            
            html += `
                <tr>
                    <td class="class-cell">${displayName}${countBadge}</td>
                    <td>${category}</td>
                    <td class="conf-cell">${(det.confidence * 100).toFixed(1)}%</td>
                    <td class="ocr-cell">${ocr}</td>
                </tr>
            `;
        });
        
        detectionsTbody.innerHTML = html;
    }

    function updateDetectionsTableFromStream(uniqueDetections) {
        if (!uniqueDetections || uniqueDetections.length === 0) {
            clearTableLogs();
            return;
        }
        
        tableCount.textContent = `${uniqueDetections.length} biển báo`;
        
        let html = '';
        uniqueDetections.forEach(det => {
            const displayName = det.class_name_vi || det.class_name;
            const category = det.category || getVietnamCategory(det.class_name);
            const countBadge = det.count > 1 ? ` <span class="badge">x${det.count}</span>` : '';
            const ocr = det.ocr_text || '—';
            
            html += `
                <tr>
                    <td class="class-cell">${displayName}${countBadge}</td>
                    <td>${category}</td>
                    <td class="conf-cell">${(det.confidence * 100).toFixed(1)}%</td>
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
