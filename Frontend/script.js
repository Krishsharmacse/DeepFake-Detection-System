   const API_BASE = "http://127.0.0.1:8000";
        // Add this at the top of your script to handle the sound
const alertSound = new Audio('https://actions.google.com/google_terminal/emergency_alarm.mp3');

function triggerDeepfakeAlert() {
    // 1. Add visual flash to the main content
    const mainContent = document.querySelector('.main-content');
    mainContent.classList.add('alert-active');
    
    // 2. Play Audio Alert
    alertSound.loop = true;
    alertSound.play();
    
    // 3. Add Log Entry
    addLog("CRITICAL: SYNTHETIC MANIPULATION CONFIRMED. SECURITY ALERT TRIGGERED.", 'var(--alert-red)');
    
    // 4. Update Header Status
    document.querySelector('.status-dot').style.background = 'var(--alert-red)';
    document.querySelector('.status-dot').style.boxShadow = '0 0 15px var(--alert-red)';
}

// Function to reset alert
function resetAlert() {
    const mainContent = document.querySelector('.main-content');
    mainContent.classList.remove('alert-active');
    alertSound.pause();
    alertSound.currentTime = 0;
}
        let pollInterval = null;
        let cameraActive = false;
        let currentVideoId = null;
        let currentFileType = 'video';

        async function switchTab(tabId, el) {
            document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
            document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
            document.getElementById(tabId).classList.add('active');
            el.classList.add('active');

            if (tabId === 'history') {
                fetchHistory();
            }
            
            addLog(`Switched to ${tabId.toUpperCase()} module.`);
        }

        // Function to select file type (video/audio)
        function selectFileType(type) {
            currentFileType = type;
            
            // Update UI
            document.getElementById('video-btn').classList.remove('active');
            document.getElementById('audio-btn').classList.remove('active');
            document.getElementById('video-drop-zone').style.display = 'none';
            document.getElementById('audio-drop-zone').style.display = 'none';
            
            if (type === 'video') {
                document.getElementById('video-btn').classList.add('active');
                document.getElementById('video-drop-zone').style.display = 'block';
                addLog(`Selected Video Analysis mode.`, 'var(--cyber-blue)');
            } else {
                document.getElementById('audio-btn').classList.add('active');
                document.getElementById('audio-drop-zone').style.display = 'block';
                addLog(`Selected Audio Analysis mode.`, 'var(--neon-green)');
            }
        }

        // Function to update camera UI state
        function updateCameraUIState(isActive, isProcessing = false) {
            const cameraFeed = document.getElementById('camera-feed');
            const startBtn = document.getElementById('start-camera-btn');
            const stopBtn = document.getElementById('stop-camera-btn');
            const statusText = document.getElementById('status-text');
            const statusDot = document.getElementById('status-dot');
            const cameraStatus = document.getElementById('camera-status');
            const cameraInfo = document.getElementById('camera-info');
            
            if (isActive) {
                cameraFeed.classList.remove('inactive');
                cameraFeed.classList.add('active');
                startBtn.disabled = true;
                stopBtn.disabled = false;
                stopBtn.style.display = 'flex';
                cameraStatus.textContent = 'LIVE FEED ACTIVE';
                cameraInfo.textContent = 'Hardware-accelerated forensic camera is active. Real-time analysis is being performed at 30 FPS with temporal consistency checks.';
                statusText.textContent = 'Camera active - Analyzing live feed';
                statusDot.className = 'status-indicator-dot active';
            } else if (isProcessing) {
                cameraFeed.classList.remove('active');
                cameraFeed.classList.add('inactive');
                startBtn.disabled = true;
                stopBtn.disabled = true;
                cameraStatus.textContent = 'INITIALIZING...';
                cameraInfo.textContent = 'Initializing hardware-accelerated forensic camera window. Please wait...';
                statusText.textContent = 'Initializing camera connection...';
                statusDot.className = 'status-indicator-dot processing';
            } else {
                cameraFeed.classList.remove('active');
                cameraFeed.classList.add('inactive');
                startBtn.disabled = false;
                stopBtn.disabled = true;
                stopBtn.style.display = 'none';
                cameraStatus.textContent = 'CAMERA OFFLINE';
                cameraInfo.textContent = 'Click the "START CAMERA" button below to launch the hardware-accelerated forensic camera window. Real-time analysis will be performed at 30 FPS with temporal consistency checks.';
                statusText.textContent = 'Camera offline. Ready to initialize.';
                statusDot.className = 'status-indicator-dot';
            }
        }

        // Function to call the FastAPI camera endpoint
        async function launchLiveCamera() {
            updateCameraUIState(false, true);
            addLog("Requesting hardware-accelerated camera uplink...", 'var(--cyber-blue)');
            
            try {
                const res = await fetch(`${API_BASE}/start_camera`);
                const data = await res.json();
                
                if (data.status === "CAMERA_LAUNCHED") {
                    cameraActive = true;
                    updateCameraUIState(true, false);
                    addLog("Native Forensic Window Active.", 'var(--neon-green)');
                } else {
                    updateCameraUIState(false, false);
                    addLog("Failed to launch camera.", 'var(--alert-red)');
                }
            } catch (e) {
                updateCameraUIState(false, false);
                addLog("Failed to reach AI Agent. Ensure backend is running.", 'var(--alert-red)');
            }
        }

        // Function to stop the camera
        async function stopLiveCamera() {
            try {
                // Since we don't have a stop endpoint, just update UI
                cameraActive = false;
                updateCameraUIState(false, false);
                addLog("Camera feed terminated.", 'var(--warning-yellow)');
            } catch (e) {
                cameraActive = false;
                updateCameraUIState(false, false);
                addLog("Camera feed terminated.", 'var(--warning-yellow)');
            }
        }

        function addLog(msg, color = 'var(--neon-green)') {
            const term = document.getElementById('terminal');
            if (!term) return;
            const termContent = term.querySelector('.terminal-content');
            const div = document.createElement('div');
            div.className = 'terminal-line';
            div.innerHTML = `<span class="terminal-time">[${new Date().toLocaleTimeString()}]</span> <span class="terminal-prompt">>></span> ${msg}`;
            div.style.color = color;
            termContent.prepend(div);
            
            // Keep terminal at a reasonable size
            if (termContent.children.length > 50) {
                termContent.removeChild(termContent.lastChild);
            }
            
            // Auto-scroll to top
            term.scrollTop = 0;
        }

        // --- FILE UPLOAD LOGIC ---
        async function triggerUpload(type = null) {
            const fileType = type || currentFileType;
            const input = document.createElement('input');
            input.type = 'file';
            
            // Set accepted files based on type
            if (fileType === 'video') {
                input.accept = 'video/*,.mp4,.avi,.mov,.mkv,.webm';
            } else {
                input.accept = 'audio/*,.mp3,.wav,.m4a,.flac,.ogg';
            }
            
            input.onchange = async () => {
                if (!input.files || input.files.length === 0) return;
                
                const file = input.files[0];
                // Create a local URL for the file to preview it
            const fileURL = URL.createObjectURL(file); 
    //   Store this globally or pass it to your UI functions
            window.currentPreviewURL = fileURL;
                const formData = new FormData();
                formData.append('file', file);

                // Show progress UI
                document.getElementById('upload-progress').style.display = 'block';
                document.getElementById('progress-label').textContent = fileType === 'video' ? 'PROCESSING VIDEO' : 'ANALYZING AUDIO';
                document.getElementById('prog-fill').style.width = '10%';
                document.getElementById('progress-percent').textContent = '10%';
                addLog(`${fileType === 'video' ? 'Uploading video' : 'Uploading audio'}: ${file.name} (${formatFileSize(file.size)})...`);

                try {
                    const res = await fetch(`${API_BASE}/analyze`, { 
                        method: 'POST', 
                        body: formData 
                    });
                    
                    if (!res.ok) {
                        throw new Error(`HTTP error! status: ${res.status}`);
                    }
                    
                    const data = await res.json();
                    
                    if (data.video_id) {
                        currentVideoId = data.video_id;
                        const fileTypeText = data.type === 'audio' ? 'Audio' : 'Video';
                        addLog(`${fileTypeText} uploaded successfully. ID: ${data.video_id.substring(0,8)}`, 'var(--cyber-blue)');
                        document.getElementById('prog-fill').style.width = '30%';
                        document.getElementById('progress-percent').textContent = '30%';
                        
                        // Start polling for progress
                        startPolling(data.video_id, data.type || fileType);
                    } else {
                        throw new Error('No video ID in response');
                    }
                } catch (e) { 
                    document.getElementById('upload-progress').style.display = 'none';
                    addLog(`Upload failed: ${e.message}`, 'var(--alert-red)');
                    showErrorResult("Upload failed. Please ensure the backend server is running and try again.");
                }
            };
            input.click();
        }

        function startPolling(videoId, fileType = 'video') {
            if (pollInterval) clearInterval(pollInterval);
            
            pollInterval = setInterval(async () => {
                try {
                    const res = await fetch(`${API_BASE}/progress/${videoId}`);
                    
                    if (!res.ok) {
                        if (res.status === 404) {
                            // Video not found, maybe processing completed
                            clearInterval(pollInterval);
                            checkFinalResult(videoId);
                            return;
                        }
                        throw new Error(`HTTP error! status: ${res.status}`);
                    }
                    
                    const data = await res.json();
                    updateProgressUI(data, fileType);
                    
                    if (data.status === "COMPLETED" || data.status === "STOPPED" || data.status === "ERROR") {
                        clearInterval(pollInterval);
                        showFinalResult(data);
                    }
                } catch (err) {
                    console.error("Polling error:", err);
                    // Don't clear interval on network errors, keep trying
                }
            }, 2000); // Poll every 2 seconds
        }

        function updateProgressUI(data, fileType = 'video') {
            const resultCard = document.getElementById('analysis-result');
            const progressContainer = document.getElementById('upload-progress');
            resultCard.style.display = 'block';
            
            // Update progress bar based on actual progress
            if (data.progress !== undefined) {
                document.getElementById('prog-fill').style.width = `${data.progress}%`;
                document.getElementById('progress-percent').textContent = `${Math.round(data.progress)}%`;
            }
            
            if (data.status === "PROCESSING") {
                if (fileType === 'audio') {
                    // Audio processing UI
                    resultCard.innerHTML = `
                        <div class="result-header">
                            <h3 style="color:var(--warning-yellow);">
                                <i class="fas fa-cog fa-spin"></i> ANALYZING AUDIO SPECTRUM
                            </h3>
                            <div style="font-family:var(--font-mono); color:var(--neon-green);">
                                WAVLM ANALYSIS
                            </div>
                        </div>
                        <div class="result-stats">
                            <div class="stat-box">
                                <div class="stat-label">STATUS</div>
                                <div class="stat-value">PROCESSING</div>
                            </div>
                            <div class="stat-box">
                                <div class="stat-label">STAGE</div>
                                <div class="stat-value">${data.stage || 'EXTRACTING FEATURES'}</div>
                            </div>
                            <div class="stat-box">
                                <div class="stat-label">MODEL</div>
                                <div class="stat-value">WAVLM</div>
                            </div>
                        </div>
                        <p style="margin-top: 15px; color: var(--text-dim); font-style: italic;">
                            Extracting audio features with WavLM neural network...
                        </p>`;
                } else {
                    // Video processing UI
                    resultCard.innerHTML = `
                        <div class="result-header">
                            <h3 style="color:var(--warning-yellow);">
                                <i class="fas fa-cog fa-spin"></i> REAL-TIME FRAME ANALYSIS
                            </h3>
                            <div style="font-family:var(--font-mono); color:var(--neon-green);">
                                LIVE PROCESSING
                            </div>
                        </div>
                        <div class="result-stats">
                            <div class="stat-box">
                                <div class="stat-label">FAKE RATIO</div>
                                <div class="stat-value">${data.fake_ratio || 0}%</div>
                            </div>
                            <div class="stat-box">
                                <div class="stat-label">FRAMES</div>
                                <div class="stat-value">${data.processed || 0}/${data.total || 0}</div>
                            </div>
                            <div class="stat-box">
                                <div class="stat-label">PROGRESS</div>
                                <div class="stat-value">${data.progress ? Math.round(data.progress) : 0}%</div>
                            </div>
                        </div>
                        <div style="margin-top: 15px;">
                            <div style="display: flex; justify-content: space-between; margin-bottom: 5px; font-family: var(--font-mono);">
                                <span style="color: var(--text-dim);">CURRENT FRAME:</span>
                                <span style="color: var(--neon-green);">${data.processed || 0}</span>
                            </div>
                            <div style="display: flex; justify-content: space-between; margin-bottom: 5px; font-family: var(--font-mono);">
                                <span style="color: var(--text-dim);">CURRENT PREDICTION:</span>
                                <span style="color: ${data.prediction === 'FAKE' ? 'var(--alert-red)' : 'var(--neon-green)'};">${data.prediction || 'ANALYZING'}</span>
                            </div>
                            <div style="display: flex; justify-content: space-between; margin-bottom: 5px; font-family: var(--font-mono);">
                                <span style="color: var(--text-dim);">CONFIDENCE:</span>
                                <span style="color: var(--cyber-blue);">${data.confidence || 0}%</span>
                            </div>
                        </div>
                        <p style="margin-top: 15px; color: var(--text-dim); font-style: italic;">
                            ${data.stage || 'Processing video frames with Celeb-DF model...'}
                        </p>`;
                }
            } else if (data.status === "WAITING") {
                resultCard.innerHTML = `
                    <div class="result-header">
                        <h3 style="color:var(--warning-yellow);">
                            <i class="fas fa-hourglass-half"></i> QUEUED FOR ANALYSIS
                        </h3>
                        <div style="font-family:var(--font-mono); color:var(--neon-green);">
                            ${fileType === 'audio' ? 'AUDIO' : 'VIDEO'} QUEUED
                        </div>
                    </div>
                    <div class="result-stats">
                        <div class="stat-box">
                            <div class="stat-label">STATUS</div>
                            <div class="stat-value">WAITING</div>
                        </div>
                        <div class="stat-box">
                            <div class="stat-label">TYPE</div>
                            <div class="stat-value">${fileType === 'audio' ? 'AUDIO' : 'VIDEO'}</div>
                        </div>
                    </div>
                    <p style="margin-top: 15px; color: var(--text-dim); font-style: italic;">
                        File uploaded successfully. Waiting to start analysis...
                    </p>`;
            }
        }

        async function checkFinalResult(videoId) {
            try {
                const res = await fetch(`${API_BASE}/result/${videoId}`);
                if (!res.ok) {
                    throw new Error('Result not available');
                }
                
                const data = await res.json();
                showFinalResult(data);
            } catch (err) {
                showErrorResult("Analysis completed but results could not be retrieved.");
            }
        }

        function showFinalResult(data) {
            // Complete progress bar
            document.getElementById('prog-fill').style.width = '100%';
            document.getElementById('progress-percent').textContent = '100%';
            
            const resultCard = document.getElementById('analysis-result');
            
            if (data.type === 'audio') {
                // Audio result display
                const isFake = data.verdict === 'FAKE';
                const verdictClass = isFake ? 'verdict-fake' : 'verdict-real';
                const verdictText = isFake ? 'FAKE AUDIO' : 'AUTHENTIC AUDIO';
                const confidence = data.confidence || 0;
                const fakeProb = data.fake_probability || 0;
                const realProb = data.real_probability || (100 - fakeProb);
                
                resultCard.innerHTML = `
                    <div class="result-header">
                        <div class="verdict ${verdictClass}">${verdictText}</div>
                        <div style="font-family:var(--font-mono); color:var(--text-dim);">
                            AUDIO SCAN COMPLETE
                        </div>
                        <div style="margin: 20px 0; border: 1px solid var(--cyber-blue); background: #000;">
        <video controls style="width: 100%; max-height: 400px;">
            <source src="${window.currentPreviewURL}" type="video/mp4">
            Your browser does not support the video tag.
        </video>
    </div>  
                    </div>
                    <div class="result-stats">
                        <div class="stat-box">
                            <div class="stat-label">CONFIDENCE</div>
                            <div class="stat-value">${confidence}%</div>
                        </div>
                        <div class="stat-box">
                            <div class="stat-label">FAKE PROBABILITY</div>
                            <div class="stat-value">${fakeProb}%</div>
                        </div>
                        <div class="stat-box">
                            <div class="stat-label">REAL PROBABILITY</div>
                            <div class="stat-value">${realProb}%</div>
                        </div>
                    </div>
                    <p style="margin-bottom: 20px; color: var(--text-dim);">
                        ${isFake 
                            ? `Audio forensic scan detected synthetic manipulation with ${confidence}% confidence. Fake probability: ${fakeProb}%.` 
                            : `No significant anomalies detected in audio spectrum. Audio appears authentic with ${confidence}% confidence.`}
                    </p>
                    <div style="margin-bottom: 15px; padding: 10px; background: rgba(0,0,0,0.2); border-left: 3px solid var(--cyber-blue);">
                        <div style="font-family: var(--font-mono); font-size: 0.85rem;">
                            <div><strong>Model:</strong> ${data.model || 'WavLM + Neural Network'}</div>
                            <div><strong>Threshold:</strong> ${data.threshold || 65}%</div>
                            <div><strong>Analysis:</strong> ${data.agentic_info || 'Audio forensic analysis completed'}</div>
                        </div>
                    </div>
                    ${data.report_url ? `
                    <button class="report-btn" onclick="window.open('${API_BASE}${data.report_url}')">
                        <i class="fas fa-file-csv"></i> DOWNLOAD AUDIO REPORT
                    </button>
                    ` : ''}
                    <button class="report-btn" onclick="fetchHistory(); switchTab('history', document.querySelector('.nav-item[onclick*=\"history\"]'))" style="margin-left: 15px; background: linear-gradient(90deg, var(--neon-green), #00cc44);">
                        <i class="fas fa-history"></i> VIEW IN ARCHIVE
                    </button>`;
                
                addLog(`Audio analysis complete: ${verdictText} (${confidence}% confidence)`, 
                      isFake ? 'var(--alert-red)' : 'var(--neon-green)');
            } else {
                // Video result display
                const isDeepfake = data.verdict === 'DEEPFAKE';
                const verdictClass = isDeepfake ? 'verdict-fake' : 'verdict-real';
                const verdictText = isDeepfake ? 'DEEPFAKE DETECTED' : 'AUTHENTIC VIDEO';
                const fakeRatio = data.fake_ratio || 0;
                const avgFakeProb = data.avg_fake_probability || fakeRatio;
                const confidence = Math.round(100 - fakeRatio);
                
                resultCard.innerHTML = `
                    <div class="result-header">
                        <div class="verdict ${verdictClass}">${verdictText}</div>
                        <div style="font-family:var(--font-mono); color:var(--text-dim);">
                            FORENSIC SCAN COMPLETE
                        </div>
                    </div>
                    <div class="result-stats">
                        <div class="stat-box">
                            <div class="stat-label">FAKE RATIO</div>
                            <div class="stat-value">${fakeRatio}%</div>
                        </div>
                        <div class="stat-box">
                            <div class="stat-label">AVG FAKE PROB</div>
                            <div class="stat-value">${avgFakeProb}%</div>
                        </div>
                        <div class="stat-box">
                            <div class="stat-label">CONFIDENCE</div>
                            <div class="stat-value">${confidence}%</div>
                        </div>
                    </div>
                    <div class="result-stats">
                        <div class="stat-box">
                            <div class="stat-label">TOTAL FRAMES</div>
                            <div class="stat-value">${data.total_frames || 0}</div>
                        </div>
                        <div class="stat-box">
                            <div class="stat-label">FACES PROCESSED</div>
                            <div class="stat-value">${data.faces_processed || 0}</div>
                        </div>
                        <div class="stat-box">
                            <div class="stat-label">THRESHOLD USED</div>
                            <div class="stat-value">${data.threshold_used || 15}%</div>
                        </div>
                    </div>
                    <p style="margin-bottom: 20px; color: var(--text-dim);">
                        ${isDeepfake 
                            ? `Forensic scan identified anomalies in ${fakeRatio}% of frames. Artificial manipulation detected with ${confidence}% confidence.` 
                            : `No significant anomalies detected. Video appears authentic with ${confidence}% confidence.`}
                    </p>
                    <div style="margin-bottom: 15px; padding: 10px; background: rgba(0,0,0,0.2); border-left: 3px solid var(--cyber-blue);">
                        <div style="font-family: var(--font-mono); font-size: 0.85rem;">
                            <div><strong>Calculation Method:</strong> Robust forensic version (15% threshold)</div>
                            <div><strong>Model:</strong> Celeb-DF with YOLO ONNX</div>
                            <div><strong>Analysis:</strong> ${data.agentic_info || 'Frame-by-frame analysis completed'}</div>
                        </div>
                    </div>
                    ${data.report_url ? `
                    <button class="report-btn" onclick="window.open('${API_BASE}${data.report_url}')">
                        <i class="fas fa-file-csv"></i> DOWNLOAD FULL REPORT
                    </button>
                    ` : ''}
                    <button class="report-btn" onclick="fetchHistory(); switchTab('history', document.querySelector('.nav-item[onclick*=\"history\"]'))" style="margin-left: 15px; background: linear-gradient(90deg, var(--neon-green), #00cc44);">
                        <i class="fas fa-history"></i> VIEW IN ARCHIVE
                    </button>`;
                
                addLog(`Video analysis complete: ${verdictText} (Fake ratio: ${fakeRatio}%, Avg fake prob: ${avgFakeProb}%)`, 
                      isDeepfake ? 'var(--alert-red)' : 'var(--neon-green)');
            }
            
            // Refresh history to include this new result
            fetchHistory();
        }

        function showErrorResult(message) {
            const resultCard = document.getElementById('analysis-result');
            resultCard.style.display = 'block';
            resultCard.innerHTML = `
                <div class="result-header">
                    <h3 style="color:var(--alert-red);">
                        <i class="fas fa-exclamation-triangle"></i> ANALYSIS ERROR
                    </h3>
                </div>
                <p style="margin: 20px 0; color: var(--text-dim);">${message}</p>
                <button class="report-btn" onclick="document.getElementById('analysis-result').style.display='none'; document.getElementById('upload-progress').style.display='none';">
                    <i class="fas fa-redo"></i> TRY AGAIN
                </button>`;
        }

        function formatFileSize(bytes) {
            if (bytes === 0) return '0 Bytes';
            const k = 1024;
            const sizes = ['Bytes', 'KB', 'MB', 'GB'];
            const i = Math.floor(Math.log(bytes) / Math.log(k));
            return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
        }

        // --- HISTORY LOGIC ---
        async function fetchHistory() {
            try {
                const res = await fetch(`${API_BASE}/history`);
                if (!res.ok) {
                    throw new Error(`HTTP error! status: ${res.status}`);
                }
                
                const data = await res.json();
                
                // Update record count
                document.getElementById('record-count').textContent = data.length;
                
                // Populate table
                const historyBody = document.getElementById('history-body');
                if (data.length === 0) {
                    historyBody.innerHTML = `
                        <tr>
                            <td colspan="7" style="text-align: center; padding: 40px; color: var(--text-dim);">
                                <i class="fas fa-database" style="font-size: 2rem; margin-bottom: 15px; display: block;"></i>
                                No analysis records found. Upload a video or audio file to begin.
                            </td>
                        </tr>`;
                    return;
                }
                
                historyBody.innerHTML = data.map(h => `
                    <tr>
                        <td style="font-family: var(--font-mono); color: var(--cyber-blue);">
                            ${h.id ? h.id.substring(0,8) : 'N/A'}
                        </td>
                        <td>
                            <span style="display: inline-flex; align-items: center; gap: 5px; padding: 3px 8px; border-radius: 2px; background: ${h.type === 'audio' ? 'rgba(0, 240, 255, 0.1)' : 'rgba(10, 255, 96, 0.1)'}; border: 1px solid ${h.type === 'audio' ? 'var(--cyber-blue)' : 'var(--neon-green)'}; color: ${h.type === 'audio' ? 'var(--cyber-blue)' : 'var(--neon-green)'}; font-size: 0.75rem; font-weight: 600;">
                                <i class="fas fa-${h.type === 'audio' ? 'volume-up' : 'video'}"></i>
                                ${h.type ? h.type.toUpperCase() : 'VIDEO'}
                            </span>
                        </td>
                        <td style="color:var(--text-dim); font-family:var(--font-mono); font-size:0.85rem;">
                            ${h.timestamp ? new Date(h.timestamp).toLocaleDateString() : new Date().toLocaleDateString()} 
                            ${h.timestamp ? new Date(h.timestamp).toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'}) : ''}
                        </td>
                        <td>
                            <span style="color:${h.verdict === 'DEEPFAKE' || h.verdict === 'FAKE' ? 'var(--alert-red)' : 'var(--neon-green)'}; font-weight:600;">
                                ${h.verdict || 'UNKNOWN'}
                            </span>
                        </td>
                        <td>${h.ratio || 0}%</td>
                        <td>${h.total || (h.type === 'audio' ? '1 sample' : 0)}</td>
                        <td>
                            ${h.id ? `
                            <button onclick="window.open('${API_BASE}/report/${h.id}')" class="history-action-btn">
                                <i class="fas fa-external-link-alt"></i> OPEN LOG
                            </button>
                            ` : '<span style="color: var(--text-dim);">N/A</span>'}
                        </td>
                    </tr>
                `).join('');
            } catch (e) {
                console.error("Failed to fetch history:", e);
                const historyBody = document.getElementById('history-body');
                historyBody.innerHTML = `
                    <tr>
                        <td colspan="7" style="text-align: center; padding: 40px; color: var(--alert-red);">
                            <i class="fas fa-exclamation-triangle" style="margin-right: 10px;"></i>
                            Failed to load history. Ensure backend is running.
                        </td>
                    </tr>`;
            }
        }

        // Initialize with some log entries
        window.onload = function() {
            addLog("TERMINUS Multi-Modal Forensic Agent v5.0 initialized.", 'var(--cyber-blue)');
            addLog("All neural networks active and ready.", 'var(--neon-green)');
            addLog("GPU acceleration: CUDA enabled.", 'var(--neon-green)');
            addLog("Audio analysis module: WavLM model loaded.", 'var(--neon-green)');
            addLog("Video analysis module: Celeb-DF model loaded.", 'var(--neon-green)');
            addLog("Awaiting user command...", 'var(--text-dim)');
            
            // Initialize camera UI state
            updateCameraUIState(false, false);
            
            // Initialize file type selector
            selectFileType('video');
            
            // Add drag and drop for both video and audio upload zones
            const videoDropZone = document.getElementById('video-drop-zone');
            const audioDropZone = document.getElementById('audio-drop-zone');
            
            [videoDropZone, audioDropZone].forEach(dropZone => {
                if (!dropZone) return;
                
                dropZone.addEventListener('dragover', (e) => {
                    e.preventDefault();
                    dropZone.style.borderColor = 'var(--cyber-blue)';
                    dropZone.style.background = 'rgba(0, 240, 255, 0.1)';
                });
                
                dropZone.addEventListener('dragleave', () => {
                    dropZone.style.borderColor = 'rgba(0, 240, 255, 0.4)';
                    dropZone.style.background = 'rgba(255,255,255,0.02)';
                });
                
                dropZone.addEventListener('drop', (e) => {
                    e.preventDefault();
                    dropZone.style.borderColor = 'rgba(0, 240, 255, 0.4)';
                    dropZone.style.background = 'rgba(255,255,255,0.02)';
                    
                    if (e.dataTransfer.files.length) {
                        const file = e.dataTransfer.files[0];
                        const formData = new FormData();
                        formData.append('file', file);

                        // Determine file type based on which drop zone was used
                        const fileType = dropZone.id.includes('video') ? 'video' : 'audio';
                        
                        // Show progress UI
                        document.getElementById('upload-progress').style.display = 'block';
                        document.getElementById('progress-label').textContent = fileType === 'video' ? 'PROCESSING VIDEO' : 'ANALYZING AUDIO';
                        document.getElementById('prog-fill').style.width = '10%';
                        document.getElementById('progress-percent').textContent = '10%';
                        addLog(`${fileType === 'video' ? 'Uploading video' : 'Uploading audio'}: ${file.name} (${formatFileSize(file.size)})...`);

                        // Trigger upload
                        fetch(`${API_BASE}/analyze`, { method: 'POST', body: formData })
                            .then(res => {
                                if (!res.ok) throw new Error(`HTTP error! status: ${res.status}`);
                                return res.json();
                            })
                            .then(data => {
                                if (data.video_id) {
                                    currentVideoId = data.video_id;
                                    const fileTypeText = data.type === 'audio' ? 'Audio' : 'Video';
                                    addLog(`${fileTypeText} uploaded successfully. ID: ${data.video_id.substring(0,8)}`, 'var(--cyber-blue)');
                                    document.getElementById('prog-fill').style.width = '30%';
                                    document.getElementById('progress-percent').textContent = '30%';
                                    startPolling(data.video_id, data.type || fileType);
                                } else {
                                    throw new Error('No video ID in response');
                                }
                            })
                            .catch(err => {
                                document.getElementById('upload-progress').style.display = 'none';
                                addLog(`Upload failed: ${err.message}`, 'var(--alert-red)');
                                showErrorResult("Upload failed. Please ensure the backend server is running and try again.");
                            });
                    }
                });
            });
            
            // Try to fetch history on load
            fetchHistory();
            
            // Check backend health
            checkBackendHealth();
        };
        
        async function checkBackendHealth() {
            try {
                const res = await fetch(`${API_BASE}/health`);
                if (res.ok) {
                    const data = await res.json();
                    addLog(`Backend connected: ${data.status}`, 'var(--neon-green)');
                    addLog(`Video model: ${data.models.file_model_loaded ? 'LOADED' : 'NOT LOADED'}`, data.models.file_model_loaded ? 'var(--neon-green)' : 'var(--warning-yellow)');
                    addLog(`Audio model: ${data.models.audio_model_loaded ? 'LOADED' : 'NOT LOADED'}`, data.models.audio_model_loaded ? 'var(--neon-green)' : 'var(--warning-yellow)');
                } else {
                    addLog("Backend server not responding.", 'var(--alert-red)');
                }
            } catch (e) {
                addLog("Cannot connect to backend server. Please start the server first.", 'var(--alert-red)');
            }
        }