async function uploadImage() {
    const fileInput = document.getElementById('imageInput');
    const resultDiv = document.getElementById('result');
    
    if (!fileInput.files[0]) {
        alert("Please select an image file first.");
        return;
    }

    const formData = new FormData();
    formData.append('file', fileInput.files[0]);

    resultDiv.innerHTML = `<div class="loading-spinner"></div> Processing Image Analysis...`;
    resultDiv.className = "result-processing";

    try {
        const response = await fetch('/analyze/image', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.error) {
            resultDiv.innerText = "Error: " + data.error;
            resultDiv.className = "result-error";
        } else {
            displayResult(data, 'image');
        }
    } catch (error) {
        console.error("Error:", error);
        resultDiv.innerText = "Error connecting to backend.";
        resultDiv.className = "result-error";
    }
}

async function uploadAudio() {
    const fileInput = document.getElementById('audioInput');
    const resultDiv = document.getElementById('result');
    
    if (!fileInput.files[0]) {
        alert("Please select an audio file first.");
        return;
    }

    const formData = new FormData();
    formData.append('file', fileInput.files[0]);

    resultDiv.innerHTML = `<div class="loading-spinner"></div> Analyzing Audio Signal...`;
    resultDiv.className = "result-processing";

    try {
        const response = await fetch('/analyze/audio', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.error) {
            resultDiv.innerText = "Error: " + data.error;
            resultDiv.className = "result-error";
        } else {
            displayResult(data, 'audio');
        }
    } catch (error) {
        console.error("Error:", error);
        resultDiv.innerText = "Error connecting to backend.";
        resultDiv.className = "result-error";
    }
}

function displayResult(data, type) {
    const resultDiv = document.getElementById('result');
    const score = data.ai_score;
    const isAI = score >= 80;
    const isReal = score <= 20;
    
    let color = "#fbbf24"; // Amber (Uncertain)
    if (isAI) color = "#f87171"; // Red
    if (isReal) color = "#34d399"; // Green

    let html = `
        <div class="result-header" style="border-left: 5px solid ${color}">
            <div class="score-circle" style="border-color: ${color}; color: ${color}">
                ${score}%
                <span>AI Score</span>
            </div>
            <div class="verdict-text">
                <h3 style="color: ${color}">${data.label}</h3>
                <p>${data.message}</p>
                <span class="conf-badge conf-${data.confidence}">${data.confidence.toUpperCase()} CONFIDENCE</span>
            </div>
        </div>

        <div class="analysis-grid">
            <div class="analysis-section">
                <h4>${type === 'image' ? 'Neural Network Analysis' : 'Temporal Analysis'}</h4>
                ${renderStats(type === 'image' ? data.cnn_layers : data.lstm_analysis)}
            </div>
            <div class="analysis-section">
                <h4>${type === 'image' ? 'Pixel Consistency' : 'Frequency Analysis'}</h4>
                ${renderStats(type === 'image' ? data.pixel_breakdown : data.cnn_frequency)}
            </div>
        </div>
    `;

    resultDiv.innerHTML = html;
    resultDiv.className = `result-card confidence-${data.confidence}`;
}

function renderStats(stats) {
    let html = '<div class="stats-list">';
    for (const [key, value] of Object.entries(stats)) {
        const label = key.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
        html += `
            <div class="stat-item">
                <span class="stat-label">${label}</span>
                <div class="stat-bar-container">
                    <div class="stat-bar" style="width: ${value}%"></div>
                </div>
                <span class="stat-value">${value}%</span>
            </div>
        `;
    }
    html += '</div>';
    return html;
}
