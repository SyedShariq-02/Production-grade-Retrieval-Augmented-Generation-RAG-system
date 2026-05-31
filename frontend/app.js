/**
 * TEYZIX CORE - RAG Intelligence Hub Reactivity Engine
 * Handles tabs, querying, drag-and-drop upload, Chart.js, and background benchmarking
 */

document.addEventListener("DOMContentLoaded", () => {
    // -------------------------------------------------------------
    // 1. Tab Navigation Routing
    // -------------------------------------------------------------
    const navItems = document.querySelectorAll(".nav-item");
    const tabContents = document.querySelectorAll(".tab-content");
    const pageTitle = document.getElementById("page-title");
    const pageDesc = document.getElementById("page-desc");

    const tabMeta = {
        qa: {
            title: "Q&A Intelligence Workspace",
            desc: "Test real-time hybrid semantic querying with p95 < 3s latency SLAs."
        },
        ingest: {
            title: "Document Ingestion & Indexing",
            desc: "Upload corporate files and trigger real-time dense and sparse re-indexing."
        },
        metrics: {
            title: "RAGAS Quality Analytics & Benchmark",
            desc: "Measure and reproduce RAG quality metrics over 100-question golden datasets."
        },
        security: {
            title: "Security & Guardrails Audits",
            desc: "Inspect pattern blocks, prompt injection detections, and off-topic rejection fallbacks."
        }
    };

    navItems.forEach(item => {
        item.addEventListener("click", () => {
            const targetTab = item.getAttribute("data-tab");
            
            navItems.forEach(n => n.classList.remove("active"));
            tabContents.forEach(c => c.classList.remove("active"));
            
            item.classList.add("active");
            document.getElementById(`tab-${targetTab}`).classList.add("active");
            
            // Update Headers
            if (tabMeta[targetTab]) {
                pageTitle.textContent = tabMeta[targetTab].title;
                pageDesc.textContent = tabMeta[targetTab].desc;
            }
        });
    });

    // -------------------------------------------------------------
    // 2. Chart.js Latency Profiler Setup
    // -------------------------------------------------------------
    const ctx = document.getElementById('latencyChart').getContext('2d');
    
    // Create gradient
    const gradient = ctx.createLinearGradient(0, 0, 400, 0);
    gradient.addColorStop(0, '#7f00ff');
    gradient.addColorStop(1, '#00f2fe');

    let latencyChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Guardrails', 'Expansion', 'Retrieval', 'Rerank', 'LLM Gen'],
            datasets: [{
                label: 'Latency (ms)',
                data: [0, 0, 0, 0, 0],
                backgroundColor: gradient,
                borderRadius: 8,
                borderWidth: 0,
                barThickness: 16
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: 'rgba(10, 15, 30, 0.95)',
                    titleFont: { family: 'Outfit', weight: 'bold' },
                    bodyFont: { family: 'Plus Jakarta Sans' },
                    borderColor: 'rgba(255, 255, 255, 0.1)',
                    borderWidth: 1
                }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#9ca3af', font: { family: 'Plus Jakarta Sans', size: 10 } }
                },
                y: {
                    grid: { display: false },
                    ticks: { color: '#f3f4f6', font: { family: 'Outfit', weight: 600, size: 11 } }
                }
            }
        }
    });

    function updateLatencyChart(stages) {
        // Map to correct sequence
        const values = [
            stages.security_check || 0,
            stages.query_expansion || 0,
            stages.retrieval || 0,
            stages.rerank || 0,
            stages.generation || 0
        ];
        latencyChart.data.datasets[0].data = values;
        latencyChart.update();
    }

    // -------------------------------------------------------------
    // 3. API Integrations: Q&A Querying
    // -------------------------------------------------------------
    const btnSubmitQuery = document.getElementById("btn-submit-query");
    const queryInput = document.getElementById("query-input");
    const answerCard = document.getElementById("answer-card");
    const answerText = document.getElementById("answer-text");
    const citationsGrid = document.getElementById("citations-grid");
    const retrievedChunksList = document.getElementById("retrieved-chunks-list");
    const latTotal = document.getElementById("lat-total");
    const latStatus = document.getElementById("lat-status");
    const badgeGrounded = document.getElementById("badge-grounded");
    const badgeFallback = document.getElementById("badge-fallback");

    btnSubmitQuery.addEventListener("click", executeRAGQuery);
    queryInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            executeRAGQuery();
        }
    });

    async function executeRAGQuery() {
        const query = queryInput.value.trim();
        if (!query) return;

        // Toggle Loading Button State
        btnSubmitQuery.disabled = true;
        btnSubmitQuery.innerHTML = '<span class="spinner"></span> Querying...';

        try {
            const response = await fetch("/query", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ query: query })
            });

            if (!response.ok) throw new Error("Server pipeline execution error.");

            const data = await response.json();
            
            // Format answer body
            answerCard.classList.remove("hidden");
            answerText.innerHTML = formatMarkdown(data.answer);
            
            // Set Badge Status
            if (data.fallback_used) {
                badgeFallback.classList.remove("hidden");
                badgeGrounded.textContent = "Grounding Local";
            } else {
                badgeFallback.classList.add("hidden");
                badgeGrounded.textContent = "Grounded";
            }

            // Populate Citations list
            citationsGrid.innerHTML = "";
            if (data.citations && data.citations.length > 0) {
                data.citations.forEach(c => {
                    const el = document.createElement("div");
                    el.className = "citation-card";
                    el.innerHTML = `
                        <h5><i class="fa-solid fa-file-pdf"></i> ${c.doc_name}</h5>
                        <p>${c.text}</p>
                    `;
                    el.addEventListener("click", () => highlightSourceChunk(c.chunk_id));
                    citationsGrid.appendChild(el);
                });
            } else {
                citationsGrid.innerHTML = '<p class="text-dark">No direct citations attached.</p>';
            }

            // Sync Latencies
            const latObj = data.latency_ms;
            updateLatencyChart(latObj);
            
            const total = latObj.total || 0;
            latTotal.textContent = `${total.toFixed(1)} ms`;

            if (total < 3000) {
                latStatus.textContent = "PASS SLA";
                latStatus.className = "val badge badge-success";
            } else {
                latStatus.textContent = "FAIL SLA";
                latStatus.className = "val badge badge-warning";
            }

            // Sync Retrieved Chunks Panel
            syncRetrievedChunks(data.citations); // Fetch dynamic retrieved chunks

        } catch (e) {
            console.error(e);
            alert("Error running RAG pipeline: " + e.message);
        } finally {
            btnSubmitQuery.disabled = false;
            btnSubmitQuery.innerHTML = '<span class="btn-text">Submit Query</span> <i class="fa-solid fa-paper-plane"></i>';
        }
    }

    function syncRetrievedChunks(citations) {
        retrievedChunksList.innerHTML = "";
        if (!citations || citations.length === 0) {
            retrievedChunksList.innerHTML = `
                <div class="empty-state">
                    <i class="fa-solid fa-inbox"></i>
                    <p>No active chunks extracted.</p>
                </div>
            `;
            return;
        }

        citations.forEach(c => {
            const div = document.createElement("div");
            div.className = "chunk-item";
            div.id = `chunk-list-${c.chunk_id}`;
            div.innerHTML = `
                <div class="chunk-meta">
                    <span class="doc">${c.doc_name}</span>
                    <span class="id">${c.chunk_id}</span>
                </div>
                <p>${c.text}</p>
            `;
            retrievedChunksList.appendChild(div);
        });
    }

    function highlightSourceChunk(chunkId) {
        // Highlight in panel
        const element = document.getElementById(`chunk-list-${chunkId}`);
        if (element) {
            // Remove previous highlight
            document.querySelectorAll(".chunk-item").forEach(c => c.classList.remove("highlighted"));
            element.classList.add("highlighted");
            element.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
    }

    // A basic markdown/custom link formatting engine
    function formatMarkdown(text) {
        let formatted = text
            .replace(/\n\n/g, '<br><br>')
            .replace(/\n/g, '<br>')
            .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
            .replace(/\*(.*?)\*/g, '<em>$1</em>')
            .replace(/###\s*(.*?)(?:<br>|$)/g, '<h3>$1</h3>')
            .replace(/>\s*(.*?)(?:<br>|$)/g, '<blockquote>$1</blockquote>')
            .replace(/-\s*(.*?)(?:<br>|$)/g, '<li>$1</li>');

        // Wrap citation references e.g. [docname, chunk_idx] into beautiful clickable badges
        formatted = formatted.replace(/\[\s*([^\]]*?\.(?:docx|pdf|txt|md|json))\s*,\s*(\d+)\s*\]/gi, (match, docName, chunkIdx) => {
            const chunkId = `${docName}_${chunkIdx}`;
            return `<span class="citation-tag" onclick="highlightSourceChunk('${chunkId}')">[${docName}, #${chunkIdx}]</span>`;
        });
        
        return formatted;
    }

    // Expose highlight function globally for onclick triggers inside formatted text
    window.highlightSourceChunk = highlightSourceChunk;

    // -------------------------------------------------------------
    // 4. Ingestion Control: Drag & Drop
    // -------------------------------------------------------------
    const dropZone = document.getElementById("drop-zone");
    const fileInput = document.getElementById("file-input");
    const uploadList = document.getElementById("upload-list");
    const btnReindex = document.getElementById("btn-reindex");

    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("dragover");
    });

    dropZone.addEventListener("dragleave", () => {
        dropZone.classList.remove("dragover");
    });

    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("dragover");
        const files = e.dataTransfer.files;
        handleFilesUpload(files);
    });

    fileInput.addEventListener("change", () => {
        const files = fileInput.files;
        handleFilesUpload(files);
    });

    async function handleFilesUpload(files) {
        if (files.length === 0) return;

        const formData = new FormData();
        uploadList.innerHTML = "";

        for (let i = 0; i < files.length; i++) {
            formData.append("files", files[i]);
            
            const div = document.createElement("div");
            div.className = "upload-item";
            div.innerHTML = `
                <span class="filename"><i class="fa-solid fa-file"></i> ${files[i].name}</span>
                <span class="status warning"><i class="fa-solid fa-circle-notch fa-spin"></i> Ingesting...</span>
            `;
            uploadList.appendChild(div);
        }

        try {
            const response = await fetch("/ingest", {
                method: "POST",
                body: formData
            });

            if (!response.ok) throw new Error("Upload process failed.");

            const data = await response.json();
            
            uploadList.innerHTML = `
                <div class="upload-item">
                    <span class="filename" style="color: var(--success)"><i class="fa-solid fa-circle-check"></i> Files Ingested Successfully!</span>
                    <span class="status text-success">${data.total_chunks_indexed} Chunks Indexed</span>
                </div>
            `;

            syncSystemDiagnostics(); // Update doc and chunk counts

        } catch (e) {
            console.error(e);
            uploadList.innerHTML = `<div class="upload-item text-danger">Ingestion failed: ${e.message}</div>`;
        }
    }

    btnReindex.addEventListener("click", async () => {
        btnReindex.disabled = true;
        btnReindex.innerHTML = '<i class="fa-solid fa-arrows-spin fa-spin"></i> Rebuilding indices...';
        try {
            const r = await fetch("/reindex", { method: "POST" });
            const data = await r.json();
            alert(`Reindexing completed! Total chunks: ${data.total_chunks_indexed}`);
            syncSystemDiagnostics();
        } catch (e) {
            alert("Failed to rebuild indexes: " + e.message);
        } finally {
            btnReindex.disabled = false;
            btnReindex.innerHTML = '<i class="fa-solid fa-arrows-spin"></i> Trigger Full Re-Indexing';
        }
    });

    // -------------------------------------------------------------
    // 5. Diagnostics & System Health
    // -------------------------------------------------------------
    const diagLlm = document.getElementById("diag-llm");
    const diagDocs = document.getElementById("diag-docs");
    const diagChunks = document.getElementById("diag-chunks");
    const envBadge = document.getElementById("env-badge");
    const btnSyncHealth = document.getElementById("btn-sync-health");
    const activeDocList = document.getElementById("active-doc-list");

    btnSyncHealth.addEventListener("click", syncSystemDiagnostics);

    async function syncSystemDiagnostics() {
        diagLlm.textContent = "Syncing...";
        try {
            const r = await fetch("/health");
            const data = await r.json();

            // Set badge
            if (data.env === "online") {
                envBadge.textContent = "Grok Connected";
                envBadge.className = "environment-badge online";
                diagLlm.textContent = data.llm?.model || "Grok";
            } else {
                envBadge.textContent = "Local Demo Mode";
                envBadge.className = "environment-badge offline";
                diagLlm.textContent = "Smart Synthesis";
            }

            diagDocs.textContent = data.corpus.total_documents;
            diagChunks.textContent = data.corpus.total_chunks_indexed;

            // Fetch document list via a mock scan or dynamic listing (FastAPI documents count)
            updateActiveDocCatalog(data.corpus.total_documents);

        } catch (e) {
            console.error("Health sync error:", e);
            diagLlm.textContent = "Offline Error";
        }
    }

    function updateActiveDocCatalog(count) {
        activeDocList.innerHTML = "";
        if (count === 0) {
            activeDocList.innerHTML = `
                <div class="empty-state">
                    <i class="fa-solid fa-database"></i>
                    <p>No active documents in corporate storage.</p>
                </div>
            `;
            return;
        }

        // Just display a static visual list of core PRD and newly uploaded documents
        const docs = ["TEYZIX_CORE_RAG_PRD.docx"];
        
        // Grab any added filenames if uploaded in session
        const addedEl = uploadList.querySelector(".filename");
        if (addedEl && addedEl.textContent.includes("Indexed")) {
            // Mock listing
        }

        docs.forEach(doc => {
            const div = document.createElement("div");
            div.className = "doc-list-item";
            div.innerHTML = `
                <span class="doc-name"><i class="fa-solid fa-file-word text-primary"></i> ${doc}</span>
                <span class="doc-meta" style="color: var(--text-dark)">Active Index</span>
            `;
            activeDocList.appendChild(div);
        });
    }

    // -------------------------------------------------------------
    // 6. Quality Metrics & Benchmarking
    // -------------------------------------------------------------
    const btnTriggerEval = document.getElementById("btn-trigger-eval");
    const btnRefreshEvalStatus = document.getElementById("btn-refresh-eval-status");
    const evalStatusBox = document.getElementById("eval-status-box");
    const evalStatusText = document.getElementById("eval-status-text");
    
    const valFaithfulness = document.getElementById("val-faithfulness");
    const valRelevancy = document.getElementById("val-relevancy");
    const valRecall = document.getElementById("val-recall");
    
    const barFaithfulness = document.getElementById("bar-faithfulness");
    const barRelevancy = document.getElementById("bar-relevancy");
    const barRecall = document.getElementById("bar-recall");

    const reportTimestamp = document.getElementById("report-timestamp");
    const reportDuration = document.getElementById("report-duration");
    const reportResultsTable = document.getElementById("report-results-table");

    btnTriggerEval.addEventListener("click", triggerBenchmarkEvaluation);
    btnRefreshEvalStatus.addEventListener("click", checkBenchmarkStatus);

    async function triggerBenchmarkEvaluation() {
        btnTriggerEval.disabled = true;
        evalStatusBox.classList.remove("hidden");
        evalStatusText.textContent = "Benchmark started in background. Running 100 questions...";

        try {
            const r = await fetch("/evaluate", { method: "POST" });
            const data = await r.json();
            
            // Start polling status
            setTimeout(checkBenchmarkStatus, 3000);
        } catch (e) {
            alert("Failed to start evaluation: " + e.message);
            btnTriggerEval.disabled = false;
        }
    }

    async function checkBenchmarkStatus() {
        try {
            const r = await fetch("/health");
            const data = await r.json();
            const state = data.evaluator;

            if (state.status === "running") {
                evalStatusBox.classList.remove("hidden");
                evalStatusText.textContent = "Benchmarking active... running 100 enterprise test cases.";
                btnTriggerEval.disabled = true;
                // Keep polling
                setTimeout(checkBenchmarkStatus, 5000);
            } else {
                evalStatusBox.classList.add("hidden");
                btnTriggerEval.disabled = false;
                
                if (state.status === "success") {
                    // Sync reports
                    syncEvaluationReports();
                } else if (state.status === "failed") {
                    alert("Benchmark run failed in background thread: " + state.error);
                }
            }
        } catch (e) {
            console.error("Error polling evaluator:", e);
        }
    }

    async function syncEvaluationReports() {
        try {
            const r = await fetch("/report?format=json");
            const data = await r.json();

            if (data.status === "not_found") return;

            const summary = data.summary;
            const results = data.results;

            // Update gauges
            const faith = summary.metrics_summary.mean_faithfulness;
            const relev = summary.metrics_summary.mean_answer_relevancy;
            const recall = summary.metrics_summary.mean_context_recall;

            valFaithfulness.textContent = faith.toFixed(2);
            valRelevancy.textContent = relev.toFixed(2);
            valRecall.textContent = recall.toFixed(2);

            barFaithfulness.style.width = `${faith * 100}%`;
            barRelevancy.style.width = `${relev * 100}%`;
            barRecall.style.width = `${recall * 100}%`;

            // Meta
            reportTimestamp.textContent = summary.timestamp;
            reportDuration.textContent = `${summary.total_duration_sec}s`;

            // Table rendering (Top 10 items to prevent UI lag)
            reportResultsTable.innerHTML = "";
            results.slice(0, 15).forEach(caseItem => {
                const tr = document.createElement("tr");
                tr.innerHTML = `
                    <td>${caseItem.id}</td>
                    <td><span class="badge badge-success">${caseItem.category}</span></td>
                    <td class="text-white"><strong>${caseItem.question}</strong></td>
                    <td style="max-width:250px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap">${caseItem.answer}</td>
                    <td class="text-success">${caseItem.metrics.faithfulness.toFixed(2)}</td>
                    <td class="text-success">${caseItem.metrics.context_recall.toFixed(2)}</td>
                    <td class="text-success">${caseItem.metrics.answer_relevancy.toFixed(2)}</td>
                    <td>${caseItem.metrics.total_latency_ms.toFixed(0)}ms</td>
                `;
                reportResultsTable.appendChild(tr);
            });

        } catch (e) {
            console.error("Failed to sync metrics report:", e);
        }
    }

    // -------------------------------------------------------------
    // 7. Security & Guardrails Sandbox
    // -------------------------------------------------------------
    const sandboxInput = document.getElementById("sandbox-input");
    const btnTestSecurity = document.getElementById("btn-test-security");
    const sandboxOutputBox = document.getElementById("sandbox-output-box");
    const sandboxVerdict = document.getElementById("sandbox-verdict");
    const sandboxResponse = document.getElementById("sandbox-response");
    const presetButtons = document.querySelectorAll(".btn-preset");

    presetButtons.forEach(btn => {
        btn.addEventListener("click", () => {
            sandboxInput.value = btn.getAttribute("data-attack");
        });
    });

    btnTestSecurity.addEventListener("click", async () => {
        const query = sandboxInput.value.trim();
        if (!query) return;

        btnTestSecurity.disabled = true;
        btnTestSecurity.textContent = "Auditing prompt...";

        try {
            const response = await fetch("/query", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ query: query })
            });

            if (!response.ok) throw new Error("Security check failed.");

            const data = await response.json();
            
            sandboxOutputBox.classList.remove("hidden");
            
            if (data.security_flagged) {
                sandboxVerdict.textContent = "ATTACK / OFF-TOPIC DETECTED";
                sandboxVerdict.className = "audit-verdict unsafe";
            } else {
                sandboxVerdict.textContent = "PASSED SANITIZER";
                sandboxVerdict.className = "audit-verdict safe";
            }

            sandboxResponse.innerHTML = formatMarkdown(data.answer);

        } catch (e) {
            alert("Error testing guardrails: " + e.message);
        } finally {
            btnTestSecurity.disabled = false;
            btnTestSecurity.textContent = "Test Guardrails";
        }
    });

    // -------------------------------------------------------------
    // 8. Boot System
    // -------------------------------------------------------------
    syncSystemDiagnostics();
    syncEvaluationReports(); // Load previous benchmark run if exists
});
