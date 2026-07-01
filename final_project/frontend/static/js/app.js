/* ==============================================================================
   File: app.js
   Purpose: Client-side dynamic scripting for SLM Studio Dashboard.
   Why this file exists: To coordinate frontend actions, UI updates, and AJAX
                        REST calls for uploads, training loops, chat sessions, 
                        and checkpoint management.
   ============================================================================== */

let lossChartObj = null;
let statusInterval = null;
let configLoaded = false;

document.addEventListener("DOMContentLoaded", () => {
    setupSliders();
    initializeChart();
    
    // Load initial states from backend database
    loadDatasetInfo();
    loadVocabulary();
    loadUploadedFiles();
    loadChatHistory();
    loadCheckpointList();
    
    setupDropzone();
    
    // Start background thread status polling
    startStatusPolling();
});

// Switch panels/tabs
function switchTab(tabId) {
    document.querySelectorAll(".nav-menu button").forEach(btn => btn.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach(tab => tab.classList.remove("active"));
    
    const targetBtn = document.getElementById(`btn-${tabId}`);
    const targetTab = document.getElementById(`tab-${tabId}`);
    
    if (targetBtn && targetTab) {
        targetBtn.classList.add("active");
        targetTab.classList.add("active");
    }
    
    // Refresh states when loading relevant tabs
    if (tabId === 'upload') {
        loadUploadedFiles();
    } else if (tabId === 'dataset') {
        loadDatasetInfo();
        loadVocabulary();
    } else if (tabId === 'models') {
        loadCheckpointList();
    }
}

// Bind ranges to readouts
function setupSliders() {
    const sliders = [
        { id: "slider-temp", valId: "val-temp", transform: v => parseFloat(v).toFixed(2) },
        { id: "slider-topk", valId: "val-topk", transform: v => parseInt(v) },
        { id: "slider-topp", valId: "val-topp", transform: v => parseFloat(v).toFixed(2) },
        { id: "slider-len", valId: "val-len", transform: v => parseInt(v) }
    ];
    
    sliders.forEach(s => {
        const input = document.getElementById(s.id);
        const display = document.getElementById(s.valId);
        if (input && display) {
            input.addEventListener("input", (e) => {
                display.textContent = s.transform(e.target.value);
            });
        }
    });
}

// Drag & drop setups
function setupDropzone() {
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("file-input");
    
    if (!dropzone || !fileInput) return;
    
    dropzone.addEventListener("click", () => fileInput.click());
    
    dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("hover");
    });
    
    dropzone.addEventListener("dragleave", () => {
        dropzone.classList.remove("hover");
    });
    
    dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("hover");
        if (e.dataTransfer.files.length > 0) {
            uploadFile(e.dataTransfer.files[0]);
        }
    });
    
    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            uploadFile(e.target.files[0]);
        }
    });
}

// Send file upload requests
function uploadFile(file) {
    const formData = new FormData();
    formData.append("file", file);
    
    const progressContainer = document.getElementById("upload-progress");
    const progressBar = progressContainer.querySelector(".progress-bar-inner");
    const progressText = progressContainer.querySelector(".upload-status-text");
    const feedback = document.getElementById("upload-feedback");
    
    progressContainer.style.display = "block";
    progressBar.style.width = "30%";
    progressText.textContent = `Ingesting ${file.name}...`;
    feedback.innerHTML = "";
    
    const appendCheckbox = document.getElementById("checkbox-append-mode");
    const appendVal = appendCheckbox ? appendCheckbox.checked : false;
    formData.append("append", appendVal);
    
    fetch("/api/upload", {
        method: "POST",
        body: formData
    })
    .then(res => {
        progressBar.style.width = "100%";
        return res.json();
    })
    .then(data => {
        if (data.status === "error") throw new Error(data.message);
        
        progressText.textContent = "Extraction and clean completed!";
        feedback.innerHTML = `<div class="device-tag" style="background: rgba(16, 185, 129, 0.1); border-color: var(--success-color); color: var(--success-color); margin-top: 1rem; width: 100%;">
            Successfully imported: ${data.message} (extracted ${data.data.char_count} characters).
        </div>`;
        
        loadUploadedFiles();
        loadDatasetInfo();
        loadVocabulary();
        loadChatHistory(); // Clear or update chat list if corpus resets
    })
    .catch(err => {
        progressText.textContent = "Processing failed.";
        feedback.innerHTML = `<div class="device-tag" style="background: rgba(239, 68, 68, 0.1); border-color: var(--danger-color); color: var(--danger-color); margin-top: 1rem; width: 100%;">
            Error: ${err.message}
        </div>`;
    });
}

// Fetch files from database metadata list
function loadUploadedFiles() {
    fetch("/api/uploaded_files")
    .then(res => res.json())
    .then(res => {
        const tbody = document.getElementById("uploaded-files-body");
        if (!tbody) return;
        
        tbody.innerHTML = "";
        const files = res.data.files;
        
        if (files.length === 0) {
            tbody.innerHTML = `<tr><td colspan="4" style="text-align: center; color: var(--text-secondary);">No documents uploaded yet. Add files above.</td></tr>`;
            return;
        }
        
        files.forEach(f => {
            const row = document.createElement("tr");
            row.innerHTML = `
                <td><strong>${escapeHTML(f.filename)}</strong></td>
                <td>${f.size.toLocaleString()}</td>
                <td>${f.char_count.toLocaleString()}</td>
                <td>
                    <button class="card-btn delete" style="padding: 0.3rem 0.7rem; font-size: 0.75rem;" onclick="deleteUploadedFile('${f.filename}')">Purge</button>
                </td>
            `;
            tbody.appendChild(row);
        });
    });
}

// Purge target uploaded document
function deleteUploadedFile(filename) {
    if (!confirm(`Are you sure you want to delete '${filename}' and rebuild the corpus?`)) return;
    
    fetch("/api/uploaded_files/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename })
    })
    .then(res => res.json())
    .then(res => {
        alert(res.message);
        loadUploadedFiles();
        loadDatasetInfo();
    });
}

// Fetch dataset snippets
function loadDatasetInfo() {
    fetch("/api/dataset")
    .then(res => res.json())
    .then(res => {
        if (res.status === "error") return;
        const textPre = document.getElementById("dataset-raw-text");
        const tokenDiv = document.getElementById("dataset-encoded-tokens");
        
        if (textPre) textPre.textContent = res.data.snippet;
        if (tokenDiv) {
            tokenDiv.innerHTML = "";
            res.data.tokenized_ids.forEach(id => {
                const badge = document.createElement("span");
                badge.className = "token-badge";
                badge.textContent = id;
                tokenDiv.appendChild(badge);
            });
        }
    });
}

// Load vocabulary mappings
function loadVocabulary() {
    fetch("/api/vocab")
    .then(res => res.json())
    .then(res => {
        const tbody = document.getElementById("vocab-table-body");
        if (!tbody || res.status === "error") return;
        
        tbody.innerHTML = "";
        const vocab = res.data.vocab;
        
        vocab.forEach((char, id) => {
            const row = document.createElement("tr");
            let charRep = char;
            let detail = "Standard Character";
            
            if (char === "\n") {
                charRep = "\\n";
                detail = "Newline (Structural)";
            } else if (char === " ") {
                charRep = "[Space]";
                detail = "Word Boundary";
            } else if (char === "<pad>") {
                charRep = "<pad>";
                detail = "Padding Character";
            } else if (char === "<unk>") {
                charRep = "<unk>";
                detail = "Unknown Character placeholder";
            }
            
            row.innerHTML = `
                <td><strong>${id}</strong></td>
                <td><span style="font-family: 'Space Grotesk', monospace; color: var(--accent-color); font-size: 1.1rem;">${charRep}</span></td>
                <td><span class="status-text">${detail}</span></td>
            `;
            tbody.appendChild(row);
        });
    });
}

// Chart.js config
function initializeChart() {
    const ctx = document.getElementById("lossChart");
    if (!ctx) return;
    
    lossChartObj = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Cross Entropy Loss',
                data: [],
                borderColor: '#8b5cf6',
                borderWidth: 2,
                tension: 0.15,
                pointRadius: 1.5,
                fill: false
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#9ca3af', font: { family: 'Space Grotesk' } }
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#9ca3af', font: { family: 'Space Grotesk' } }
                }
            },
            plugins: {
                legend: { display: false }
            }
        }
    });
    
    // Auto-load history on boot
    refreshLossChart();
}

// Start active optimization
function startTraining() {
    const epochs = document.getElementById("input-epochs").value;
    const lr = document.getElementById("input-lr").value;
    const batch_size = document.getElementById("input-batch").value;
    const context_len = document.getElementById("input-context").value;
    const embed_dim = document.getElementById("input-dim").value;
    const num_heads = document.getElementById("input-heads").value;
    const num_layers = document.getElementById("input-layers").value;
    
    // Reset UI metrics before training starts
    document.getElementById("metric-loss").textContent = "0.0000";
    document.getElementById("metric-perplexity").textContent = "0.00";
    document.getElementById("metric-epoch").textContent = `0 / ${epochs}`;
    document.getElementById("training-progress-bar").style.width = "0%";
    document.getElementById("training-progress-percent").textContent = "0%";
    document.getElementById("console-logs").textContent = "Starting optimization loop...\n";
    
    // Clear loss graph points
    if (lossChartObj) {
        lossChartObj.data.labels = [];
        lossChartObj.data.datasets[0].data = [];
        lossChartObj.update();
    }
    
    document.getElementById("btn-start-train").disabled = true;
    document.getElementById("btn-stop-train").disabled = false;
    
    fetch("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ epochs, lr, batch_size, embed_dim, context_len, num_layers, num_heads })
    })
    .then(res => res.json())
    .then(res => {
        document.getElementById("console-logs").textContent = "[Console] Connecting to optimizer thread...\n";
    });
}

// Abort active training run
function stopTraining() {
    fetch("/api/train/stop", { method: "POST" })
    .then(() => {
        document.getElementById("btn-stop-train").disabled = true;
    });
}

// Periodically check trainer status values
function startStatusPolling() {
    if (statusInterval) clearInterval(statusInterval);
    
    statusInterval = setInterval(() => {
        fetch("/api/status")
        .then(res => res.json())
        .then(res => {
            if (res.status === "error") return;
            const data = res.data;
            const statusDot = document.getElementById("status-dot");
            const statusText = document.getElementById("status-text");
            const btnStart = document.getElementById("btn-start-train");
            const btnStop = document.getElementById("btn-stop-train");
            
            if (data.is_training) {
                statusDot.className = "status-dot running";
                statusText.textContent = "Training Model...";
                btnStart.disabled = true;
                btnStop.disabled = false;
            } else {
                statusDot.className = "status-dot idled";
                statusText.textContent = "System Idle";
                btnStart.disabled = false;
                btnStop.disabled = true;
            }
            
            // Set inputs to match configuration
            if (data.config && !configLoaded) {
                document.getElementById("input-epochs").value = data.config.epochs;
                document.getElementById("input-lr").value = data.config.lr;
                document.getElementById("input-batch").value = data.config.batch_size;
                document.getElementById("input-context").value = data.config.context_len;
                document.getElementById("input-dim").value = data.config.embed_dim;
                document.getElementById("input-heads").value = data.config.num_heads;
                document.getElementById("input-layers").value = data.config.num_layers;
                configLoaded = true;
            }
            
            // Set active model details in Chat Arena
            document.getElementById("chat-loaded-model").textContent = `Model: ${data.active_model_name || "Base Model (Initial)"}`;
            document.getElementById("chat-loaded-dataset").textContent = `Dataset: ${data.active_dataset || "Default Seed Corpus"}`;
            document.getElementById("chat-loaded-date").textContent = `Date: ${data.active_date || "N/A"}`;
            
            document.getElementById("metric-loss").textContent = parseFloat(data.current_loss).toFixed(4);
            document.getElementById("metric-perplexity").textContent = parseFloat(data.perplexity).toFixed(2);
            document.getElementById("metric-epoch").textContent = `${data.current_epoch} / ${data.total_epochs}`;
            
            document.getElementById("training-progress-bar").style.width = `${data.progress_percent}%`;
            document.getElementById("training-progress-percent").textContent = `${data.progress_percent}%`;
            
            const logsBox = document.getElementById("console-logs");
            if (logsBox) {
                logsBox.textContent = data.logs.join("\n");
                logsBox.scrollTop = logsBox.scrollHeight;
            }
            
            if (data.is_training) {
                refreshLossChart();
            }
        });
    }, 1000);
}

// Refresh live charts
function refreshLossChart() {
    fetch("/api/loss_history")
    .then(res => res.json())
    .then(res => {
        if (!lossChartObj || res.status === "error") return;
        const history = res.data.loss_history;
        lossChartObj.data.labels = history.map((_, i) => `Ep ${i + 1}`);
        lossChartObj.data.datasets[0].data = history;
        lossChartObj.update();
    });
}

// Conversational interface handlers
function checkChatEnter(e) {
    if (e.key === "Enter") {
        sendChatMessage();
    }
}

// Load persisted conversation lists
function loadChatHistory() {
    fetch("/api/chat/history")
    .then(res => res.json())
    .then(res => {
        const container = document.getElementById("chat-messages");
        if (!container || res.status === "error") return;
        
        container.innerHTML = "";
        const history = res.data.history;
        
        if (history.length === 0) {
            container.innerHTML = `<div class="chat-bubble ai"><div class="bubble-content">Hello! I am a custom Language Model initialized with random weights and trained entirely on your documents. What would you like to discuss?</div></div>`;
            return;
        }
        
        history.forEach(msg => {
            const bubble = document.createElement("div");
            bubble.className = `chat-bubble ${msg.role}`;
            bubble.innerHTML = `<div class="bubble-content">${escapeHTML(msg.content)}</div>`;
            container.appendChild(bubble);
        });
        container.scrollTop = container.scrollHeight;
    });
}

// Clear chat history
function clearChatHistory() {
    if (!confirm("Clear conversation logs?")) return;
    fetch("/api/chat/clear", { method: "POST" })
    .then(() => loadChatHistory());
}

// Send chat message
function sendChatMessage() {
    const input = document.getElementById("chat-input");
    const container = document.getElementById("chat-messages");
    const prompt = input.value.trim();
    
    if (!prompt) return;
    
    const userBubble = document.createElement("div");
    userBubble.className = "chat-bubble user";
    userBubble.innerHTML = `<div class="bubble-content">${escapeHTML(prompt)}</div>`;
    container.appendChild(userBubble);
    
    input.value = "";
    container.scrollTop = container.scrollHeight;
    
    // AI Generating bubble placeholder
    const aiBubble = document.createElement("div");
    aiBubble.className = "chat-bubble ai";
    aiBubble.innerHTML = `<div class="bubble-content" id="ai-generating">Aggregating parameters...</div>`;
    container.appendChild(aiBubble);
    container.scrollTop = container.scrollHeight;
    
    // Retrieve sampling parameters
    const temperature = parseFloat(document.getElementById("slider-temp").value);
    const top_k = parseInt(document.getElementById("slider-topk").value);
    const top_p = parseFloat(document.getElementById("slider-topp").value);
    const max_new_tokens = parseInt(document.getElementById("slider-len").value);
    
    fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, max_new_tokens, temperature, top_k, top_p })
    })
    .then(res => res.json())
    .then(res => {
        const bubbleContent = document.getElementById("ai-generating");
        if (res.status === "error") {
            bubbleContent.innerHTML = `<span style="color: var(--danger-color)">Error: ${res.message}</span>`;
        } else {
            bubbleContent.innerHTML = `<strong>Response:</strong><br>${escapeHTML(res.data.response)}`;
        }
        bubbleContent.removeAttribute("id");
        container.scrollTop = container.scrollHeight;
    })
    .catch(err => {
        const bubbleContent = document.getElementById("ai-generating");
        if (bubbleContent) {
            bubbleContent.innerHTML = `<span style="color: var(--danger-color)">Connection error: ${err.message}</span>`;
            bubbleContent.removeAttribute("id");
        }
    });
}

// Retrieve Checkpoint lists
function loadCheckpointList() {
    fetch("/api/models")
    .then(res => res.json())
    .then(res => {
        const container = document.getElementById("checkpoints-container");
        if (!container || res.status === "error") return;
        
        container.innerHTML = "";
        const models = res.data.models;
        
        if (models.length === 0) {
            container.innerHTML = `<p class="status-text" style="grid-column: 1/-1; text-align: center;">No checkpoints found. Start training to auto-save weights.</p>`;
            return;
        }
        
        models.forEach(m => {
            const card = document.createElement("div");
            card.className = "model-card";
            
            const h = m.hyperparams;
            const configStr = h && h.dim ? `Layers: ${h.num_layers} | Heads: ${h.num_heads} | Dim: ${h.dim} | Context: ${h.context_len}` : "N/A";
            const lossVal = typeof m.loss === 'number' ? m.loss.toFixed(4) : m.loss;
            const dateStr = new Date(m.timestamp * 1000).toLocaleString();
            
            card.innerHTML = `
                <div>
                    <div class="model-name" style="font-weight: 700; color: #fff; margin-bottom: 0.5rem;">${escapeHTML(m.filename)}</div>
                    <div class="model-meta-info" style="font-size: 0.85rem; color: var(--text-secondary); line-height: 1.5; margin-bottom: 1.2rem;">
                        <div><strong>Dataset:</strong> ${escapeHTML(m.dataset_name)}</div>
                        <div><strong>Date:</strong> ${dateStr}</div>
                        <div><strong>Epochs:</strong> ${m.epoch} | <strong>Loss:</strong> ${lossVal}</div>
                        <div><strong>Vocab Size:</strong> ${m.vocab_size} chars</div>
                        <div style="font-size: 0.75rem; background: rgba(255,255,255,0.03); padding: 0.3rem 0.5rem; border-radius: 4px; margin-top: 0.4rem; border: 1px solid var(--border-color);">
                            ${escapeHTML(configStr)}
                        </div>
                    </div>
                </div>
                <div class="model-card-actions" style="display: flex; gap: 0.4rem;">
                    <button class="card-btn load" onclick="loadCheckpoint('${m.filename}')">Load</button>
                    <button class="card-btn rename" onclick="renameCheckpoint('${m.filename}')">Rename</button>
                    <button class="card-btn delete" onclick="deleteCheckpoint('${m.filename}')">Purge</button>
                </div>
            `;
            container.appendChild(card);
        });
    });
}

// Checkpoint load
function loadCheckpoint(filename) {
    fetch("/api/models/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename })
    })
    .then(res => res.json())
    .then(res => {
        alert(res.message);
        loadDatasetInfo();
    });
}

// Checkpoint save manual
function saveModelCheckpoint() {
    const nameInput = document.getElementById("model-save-name");
    let filename = nameInput.value.trim();
    if (!filename) filename = "manual_checkpoint";
    
    fetch("/api/models/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename })
    })
    .then(res => res.json())
    .then(res => {
        alert(res.message);
        nameInput.value = "";
        loadCheckpointList();
    });
}

// Checkpoint delete
function deleteCheckpoint(filename) {
    if (!confirm(`Are you sure you want to delete checkpoint '${filename}'?`)) return;
    fetch("/api/models/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename })
    })
    .then(res => res.json())
    .then(res => {
        alert(res.message);
        loadCheckpointList();
    });
}

// Checkpoint rename
function renameCheckpoint(old_filename) {
    const new_filename = prompt(`Enter new filename for '${old_filename}':`, old_filename);
    if (!new_filename || new_filename === old_filename) return;
    
    fetch("/api/models/rename", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ old_filename, new_filename })
    })
    .then(res => res.json())
    .then(res => {
        alert(res.message);
        loadCheckpointList();
    });
}

// Helper to escape tags
function escapeHTML(str) {
    return str.replace(/[&<>'"]/g, 
        tag => ({
            '&': '&amp;',
            '<': '&lt;',
            '>': '&gt;',
            "'": '&#39;',
            '"': '&quot;'
        }[tag] || tag)
    );
}
