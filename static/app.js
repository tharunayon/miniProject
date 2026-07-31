document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');
    
    const statDocs = document.getElementById('stat-docs');
    const statChunks = document.getElementById('stat-chunks');
    const statDim = document.getElementById('stat-dim');

    const queryInput = document.getElementById('query-input');
    const topkSlider = document.getElementById('topk-slider');
    const topkVal = document.getElementById('topk-val');
    const runQueryBtn = document.getElementById('run-query-btn');
    
    const answerContainer = document.getElementById('answer-container');
    const retrievedChunksContainer = document.getElementById('retrieved-chunks-container');
    const promptInspector = document.getElementById('prompt-inspector');
    
    const chipBtns = document.querySelectorAll('.chip-btn');

    const docNameInput = document.getElementById('doc-name');
    const docContentInput = document.getElementById('doc-content');
    const ingestBtn = document.getElementById('ingest-btn');
    const resetBtn = document.getElementById('reset-btn');
    const allChunksContainer = document.getElementById('all-chunks-container');

    // 1. Tab Switching
    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            tabBtns.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));

            btn.classList.add('active');
            const target = btn.getAttribute('data-tab');
            document.getElementById(target).classList.add('active');

            if (target === 'tab-documents') {
                loadAllChunks();
            }
        });
    });

    // 2. Slider update
    topkSlider.addEventListener('input', (e) => {
        topkVal.textContent = `Top ${e.target.value}`;
    });

    // 3. Quick Chips
    chipBtns.forEach(chip => {
        chip.addEventListener('click', () => {
            queryInput.value = chip.textContent;
            runQuery();
        });
    });

    // 4. Load System Status
    async function loadStatus() {
        try {
            const res = await fetch('/api/status');
            const data = await res.json();
            statDocs.textContent = data.indexed_documents.length;
            statChunks.textContent = data.total_chunks;
            statDim.textContent = data.vector_dimension;
        } catch (err) {
            console.error("Failed to fetch status:", err);
        }
    }

    // 5. Execute RAG Query
    async function runQuery() {
        const question = queryInput.value.trim();
        const top_k = parseInt(topkSlider.value);

        if (!question) {
            alert("Please enter a question!");
            return;
        }

        runQueryBtn.disabled = true;
        runQueryBtn.textContent = "⏳ Calculating Cosine Vectors...";
        answerContainer.innerHTML = '<div class="placeholder-text">Synthesizing answer from vector matches...</div>';

        try {
            const res = await fetch('/api/query', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ question, top_k })
            });

            const data = await res.json();

            // Render Generated Answer
            answerContainer.innerHTML = `<p><strong>🤖 Synthesized Response:</strong></p><p style="margin-top: 8px;">${data.generated_answer}</p>`;

            // Render Retrieved Chunks Score Cards
            renderChunks(data.retrieved_chunks);

            // Render Context Augmented Prompt
            promptInspector.textContent = data.augmented_prompt;

        } catch (err) {
            answerContainer.innerHTML = `<p style="color: var(--accent-rose);">Error executing RAG query: ${err.message}</p>`;
        } finally {
            runQueryBtn.disabled = false;
            runQueryBtn.textContent = "⚡ Execute RAG Search";
        }
    }

    function renderChunks(chunks) {
        if (!chunks || chunks.length === 0) {
            retrievedChunksContainer.innerHTML = '<div class="placeholder-text">No relevant chunks met the similarity threshold.</div>';
            return;
        }

        retrievedChunksContainer.innerHTML = chunks.map((item, idx) => `
            <div class="chunk-item">
                <div class="chunk-header">
                    <span class="source-badge">📄 Chunk #${idx+1} [${item.chunk.source}]</span>
                    <span class="score-badge">Match Score: ${item.similarity_percentage}</span>
                </div>
                <div class="chunk-body">"${item.chunk.text}"</div>
            </div>
        `).join('');
    }

    // 6. Ingest Custom Document
    async function ingestDocument() {
        const doc_name = docNameInput.value.trim() || "custom_doc";
        const content = docContentInput.value.trim();

        if (!content) {
            alert("Please enter document content to ingest!");
            return;
        }

        ingestBtn.disabled = true;
        ingestBtn.textContent = "⏳ Ingesting & Chunking...";

        try {
            const res = await fetch('/api/ingest', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ doc_name, content })
            });
            const data = await res.json();

            alert(`Successfully ingested '${data.document_name}' into ${data.chunks_created} vector chunks!`);
            docContentInput.value = "";
            docNameInput.value = "";
            loadStatus();
            loadAllChunks();
        } catch (err) {
            alert(`Error ingesting document: ${err.message}`);
        } finally {
            ingestBtn.disabled = false;
            ingestBtn.textContent = "➕ Ingest & Chunk Document";
        }
    }

    // 7. Load all indexed chunks
    async function loadAllChunks() {
        try {
            const res = await fetch('/api/chunks');
            const data = await res.json();

            if (!data.chunks || data.chunks.length === 0) {
                allChunksContainer.innerHTML = '<div class="placeholder-text">No chunks currently stored in vector index.</div>';
                return;
            }

            allChunksContainer.innerHTML = data.chunks.map(c => `
                <div class="chunk-item">
                    <div class="chunk-header">
                        <span class="source-badge">ID: ${c.chunk_id}</span>
                        <span class="source-badge">Length: ${c.length} chars</span>
                    </div>
                    <div class="chunk-body">"${c.text}"</div>
                </div>
            `).join('');
        } catch (err) {
            allChunksContainer.innerHTML = `<div class="placeholder-text">Error loading chunks: ${err.message}</div>`;
        }
    }

    // 8. Reset Vector Store
    async function resetStore() {
        if (!confirm("Are you sure you want to clear all indexed documents from the vector store?")) return;

        try {
            await fetch('/api/reset', { method: 'POST' });
            alert("Vector store cleared!");
            loadStatus();
            loadAllChunks();
        } catch (err) {
            alert(`Failed to reset store: ${err.message}`);
        }
    }

    // Event Listeners
    runQueryBtn.addEventListener('click', runQuery);
    ingestBtn.addEventListener('click', ingestDocument);
    resetBtn.addEventListener('click', resetStore);

    // Initial Load
    loadStatus();
});
