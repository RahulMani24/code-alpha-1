// State management
let fullDataset = [];
let modelMetadata = null;
let scatterChart = null;
let currentXAxis = 'petal_length';
let currentYAxis = 'petal_width';

// Average values to reset to
const DEFAULT_VALUES = {
    sepal_length: 5.8,
    sepal_width: 3.0,
    petal_length: 4.35,
    petal_width: 1.3
};

// Flower details for UI representation
const SPECIES_DETAILS = {
    'setosa': {
        name: 'Iris Setosa',
        description: 'Known for its small, narrow petals and wide sepals. Typically found in wet meadows and marshes. Easiest to classify linearly.',
        class: 'setosa'
    },
    'versicolor': {
        name: 'Iris Versicolor',
        description: 'Displays beautiful blue-purple hues with intermediate petal and sepal dimensions. Slightly overlaps with Virginica.',
        class: 'versicolor'
    },
    'virginica': {
        name: 'Iris Virginica',
        description: 'Characterized by its long and delicate petals and large sepals. Thrives in diverse soils and represents the largest species.',
        class: 'virginica'
    }
};

// DOM Elements
const sliders = {
    sepal_length: document.getElementById('sepal_length'),
    sepal_width: document.getElementById('sepal_width'),
    petal_length: document.getElementById('petal_length'),
    petal_width: document.getElementById('petal_width')
};

const valDisplays = {
    sepal_length: document.getElementById('val-sepal_length'),
    sepal_width: document.getElementById('val-sepal_width'),
    petal_length: document.getElementById('val-petal_length'),
    petal_width: document.getElementById('val-petal_width')
};

const predictedSpeciesName = document.getElementById('predicted-species-name');
const speciesDescription = document.getElementById('species-description');
const flowerCard = document.getElementById('flower-card');
const resetBtn = document.getElementById('reset-btn');

const probs = {
    setosa: {
        text: document.getElementById('prob-setosa'),
        fill: document.getElementById('bar-fill-setosa')
    },
    versicolor: {
        text: document.getElementById('prob-versicolor'),
        fill: document.getElementById('bar-fill-versicolor')
    },
    virginica: {
        text: document.getElementById('prob-virginica'),
        fill: document.getElementById('bar-fill-virginica')
    }
};

// Initialize Application
document.addEventListener('DOMContentLoaded', () => {
    initApp();
    setupEventListeners();
});

async function initApp() {
    try {
        // Fetch model info and dataset
        await Promise.all([
            fetchModelInfo(),
            fetchDataset()
        ]);
        
        // Render scatter plot
        renderScatterChart();
        
        // Execute initial prediction
        updatePrediction();
    } catch (err) {
        console.error('Initialization failed:', err);
    }
}

function setupEventListeners() {
    // Sliders
    Object.keys(sliders).forEach(key => {
        sliders[key].addEventListener('input', (e) => {
            valDisplays[key].innerText = e.target.value;
            updatePrediction();
        });
    });

    // Reset button
    resetBtn.addEventListener('click', () => {
        Object.keys(sliders).forEach(key => {
            sliders[key].value = DEFAULT_VALUES[key];
            valDisplays[key].innerText = DEFAULT_VALUES[key];
        });
        updatePrediction();
    });

    // Chart Axis Selectors
    document.querySelectorAll('.axis-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            document.querySelectorAll('.axis-btn').forEach(b => b.classList.remove('active'));
            e.target.classList.add('active');
            
            currentXAxis = e.target.dataset.x;
            currentYAxis = e.target.dataset.y;
            
            updateChartData();
        });
    });
}

// API Calls
async function fetchModelInfo() {
    try {
        const response = await fetch('/api/model-info');
        if (!response.ok) throw new Error('API server returned error');
        modelMetadata = await response.json();
        
        // Update header information
        document.getElementById('header-model-name').innerText = modelMetadata.best_model;
        document.getElementById('header-model-accuracy').innerText = `${(modelMetadata.accuracy * 100).toFixed(1)}% Acc`;
        
        // Update diagnostics section
        document.getElementById('metrics-model-type').innerText = modelMetadata.best_model;
        document.getElementById('metrics-accuracy').innerText = `${(modelMetadata.accuracy * 100).toFixed(2)}%`;
        
        // Populate Confusion Matrix
        const cm = modelMetadata.model_performance.confusion_matrix;
        for (let i = 0; i < 3; i++) {
            for (let j = 0; j < 3; j++) {
                document.getElementById(`cm-${i}-${j}`).innerText = cm[i][j];
            }
        }
        
        // Populate Classification Report
        const report = modelMetadata.model_performance.classification_report;
        const targets = modelMetadata.target_names;
        
        targets.forEach(target => {
            const row = document.getElementById(`report-row-${target}`);
            if (row && report[target]) {
                row.querySelector('.prec').innerText = report[target].precision.toFixed(2);
                row.querySelector('.rec').innerText = report[target].recall.toFixed(2);
                row.querySelector('.f1').innerText = report[target]['f1-score'].toFixed(2);
            }
        });
    } catch (err) {
        console.error('Error fetching model metadata:', err);
    }
}

async function fetchDataset() {
    try {
        const response = await fetch('/api/dataset');
        if (!response.ok) throw new Error('Failed to load dataset');
        const json = await response.json();
        fullDataset = json.data;
    } catch (err) {
        console.error('Error loading dataset:', err);
    }
}

// Send prediction request to FastAPI
async function updatePrediction() {
    const payload = {
        sepal_length: parseFloat(sliders.sepal_length.value),
        sepal_width: parseFloat(sliders.sepal_width.value),
        petal_length: parseFloat(sliders.petal_length.value),
        petal_width: parseFloat(sliders.petal_width.value)
    };
    
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(payload)
        });
        
        if (!response.ok) throw new Error('Prediction API failure');
        
        const result = await response.json();
        renderPrediction(result);
        updateActivePointInChart(payload);
    } catch (err) {
        console.error('Prediction failed:', err);
    }
}

// Render prediction data on UI
function renderPrediction(result) {
    const speciesKey = result.species.toLowerCase();
    const details = SPECIES_DETAILS[speciesKey];
    
    if (details) {
        // Update flower card class and text
        flowerCard.className = `flower-card ${details.class}`;
        predictedSpeciesName.innerText = details.name;
        speciesDescription.innerText = details.description;
        
        // Animating the card with a slight bounce effect
        flowerCard.style.animation = 'none';
        setTimeout(() => {
            flowerCard.style.animation = 'fadeIn 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275)';
        }, 10);
    }
    
    // Update probability progress bars
    Object.keys(probs).forEach(key => {
        const probVal = result.probabilities[key] || 0;
        const percent = Math.round(probVal * 100);
        probs[key].text.innerText = `${percent}%`;
        probs[key].fill.style.width = `${percent}%`;
    });
}

// Chart.js Scatter Plot Configuration
function renderScatterChart() {
    const ctx = document.getElementById('scatterChart').getContext('2d');
    
    // Setup initial data structures group by species
    const groupedData = {
        setosa: [],
        versicolor: [],
        virginica: []
    };
    
    fullDataset.forEach(row => {
        const species = row.species.toLowerCase();
        if (groupedData[species]) {
            groupedData[species].push({
                x: row[currentXAxis],
                y: row[currentYAxis]
            });
        }
    });

    const activePoint = [{
        x: parseFloat(sliders[currentXAxis].value),
        y: parseFloat(sliders[currentYAxis].value)
    }];

    scatterChart = new Chart(ctx, {
        type: 'scatter',
        data: {
            datasets: [
                {
                    label: 'Iris Setosa',
                    data: groupedData.setosa,
                    backgroundColor: '#6366f1',
                    borderColor: 'rgba(99, 102, 241, 0.4)',
                    borderWidth: 1,
                    pointRadius: 5,
                    pointHoverRadius: 7
                },
                {
                    label: 'Iris Versicolor',
                    data: groupedData.versicolor,
                    backgroundColor: '#0ea5e9',
                    borderColor: 'rgba(14, 165, 233, 0.4)',
                    borderWidth: 1,
                    pointRadius: 5,
                    pointHoverRadius: 7
                },
                {
                    label: 'Iris Virginica',
                    data: groupedData.virginica,
                    backgroundColor: '#ec4899',
                    borderColor: 'rgba(236, 72, 153, 0.4)',
                    borderWidth: 1,
                    pointRadius: 5,
                    pointHoverRadius: 7
                },
                {
                    label: 'Current Input',
                    data: activePoint,
                    backgroundColor: '#ffffff',
                    borderColor: '#080a10',
                    borderWidth: 2,
                    pointRadius: 10,
                    pointHoverRadius: 12,
                    showLine: false,
                    // Pulse animation styling
                    shadowColor: 'rgba(255, 255, 255, 0.8)',
                    shadowBlur: 15
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'top',
                    labels: {
                        color: '#9ca3af',
                        font: {
                            family: 'Plus Jakarta Sans',
                            weight: 500,
                            size: 11
                        },
                        boxWidth: 12,
                        padding: 15
                    }
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return `${context.dataset.label}: (${context.raw.x.toFixed(2)}, ${context.raw.y.toFixed(2)})`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    title: {
                        display: true,
                        text: formatLabel(currentXAxis),
                        color: '#9ca3af',
                        font: {
                            family: 'Outfit',
                            weight: 600
                        }
                    },
                    grid: {
                        color: 'rgba(255, 255, 255, 0.04)'
                    },
                    ticks: {
                        color: '#9ca3af'
                    }
                },
                y: {
                    title: {
                        display: true,
                        text: formatLabel(currentYAxis),
                        color: '#9ca3af',
                        font: {
                            family: 'Outfit',
                            weight: 600
                        }
                    },
                    grid: {
                        color: 'rgba(255, 255, 255, 0.04)'
                    },
                    ticks: {
                        color: '#9ca3af'
                    }
                }
            }
        }
    });
}

function updateChartData() {
    if (!scatterChart) return;
    
    // Regroup data
    const groupedData = {
        setosa: [],
        versicolor: [],
        virginica: []
    };
    
    fullDataset.forEach(row => {
        const species = row.species.toLowerCase();
        if (groupedData[species]) {
            groupedData[species].push({
                x: row[currentXAxis],
                y: row[currentYAxis]
            });
        }
    });

    // Update datasets
    scatterChart.data.datasets[0].data = groupedData.setosa;
    scatterChart.data.datasets[1].data = groupedData.versicolor;
    scatterChart.data.datasets[2].data = groupedData.virginica;
    
    // Update active point
    scatterChart.data.datasets[3].data = [{
        x: parseFloat(sliders[currentXAxis].value),
        y: parseFloat(sliders[currentYAxis].value)
    }];

    // Update axis labels
    scatterChart.options.scales.x.title.text = formatLabel(currentXAxis);
    scatterChart.options.scales.y.title.text = formatLabel(currentYAxis);
    
    scatterChart.update();
}

function updateActivePointInChart(payload) {
    if (!scatterChart) return;
    
    scatterChart.data.datasets[3].data = [{
        x: payload[currentXAxis],
        y: payload[currentYAxis]
    }];
    
    scatterChart.update('none'); // Update without full layout recalculation for speed
}

// Helpers
function formatLabel(key) {
    return key
        .replace('_', ' ')
        .split(' ')
        .map(word => word.charAt(0).toUpperCase() + word.slice(1))
        .join(' ') + ' (cm)';
}
