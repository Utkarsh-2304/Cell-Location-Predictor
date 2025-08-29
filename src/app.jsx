// src/App.jsx
import React, { useState, useEffect } from 'react';
import axios from 'axios';
import './App.css'; // Import CSS file

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

function App() {
    const [file, setFile] = useState(null);
    const [modelType, setModelType] = useState("ensemble");
    const [results, setResults] = useState(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState(null);
    const [dataStatus, setDataStatus] = useState("No file loaded");
    const [modelStatus, setModelStatus] = useState("Not trained");
    const [recordsProcessed, setRecordsProcessed] = useState(0);

    const handleFileChange = (e) => {
        const selectedFile = e.target.files[0];
        setFile(selectedFile);
        setDataStatus("File loaded");
        setRecordsProcessed(0); // Reset records processed on new file
        console.log("Selected file:", selectedFile); // Debugging
    };

    const handleSubmit = async (e) => {
        e.preventDefault();
        setLoading(true);
        setError(null);
        setModelStatus("Training...");

        const formData = new FormData();
        formData.append("file", file);
        formData.append("model_type", modelType);

        console.log("File in formData:", formData.get('file')); // Debugging
        console.log("Model type in formData:", formData.get('model_type')); // Debugging

        try {
            const response = await axios.post(`${API_BASE}/api/train`, formData, {
                headers: {
                    "Content-Type": "multipart/form-data",
                },
            });
            setResults(response.data);
            setModelStatus("Trained");
            setRecordsProcessed(100); // Replace with actual number from response if available
        } catch (err) {
            setError(err.response?.data?.detail || err.message);
            setModelStatus("Training failed");
            console.error("API Error:", err); // Debugging
        } finally {
            setLoading(false);
        }
    };

    const handleModelSelect = (type) => {
        setModelType(type);
    };

    return (
        <div className="app-container">
            {/* Header */}
            <header className="app-header">
                <div className="app-header-content">
                    <h1 className="app-header-title">
                        <span className="app-header-title-cell">Cell</span> Location Predictor
                    </h1>
                    <p className="app-header-description">
                        Advanced machine learning system for cellular location triangulation
                    </p>
                </div>
            </header>

            {/* Main Content */}
            <main className="app-main">
                <div className="app-content-wrapper">
                    {/* Data Upload */}
                    <div className="app-data-upload">
                        <h2 className="app-section-title">
                            <span style={{ marginRight: '5px' }}>&#x1F4C2;</span> Data Upload
                        </h2>
                        <div className="app-upload-area" onClick={() => document.getElementById('file-upload').click()}>
                            <span style={{ fontSize: '2em', color: '#777' }}>&#x1F4C1;</span>
                            <p className="app-upload-text">Click to select CSV file</p>
                            <p className="app-upload-subtext">Or drag and drop your cellular data file here</p>
                            <p className="app-upload-subtext-small">Supports: CSV, Excel (.xlsx, .xls)</p>
                        </div>
                        <input type="file" id="file-upload" style={{ display: 'none' }} onChange={handleFileChange} />
                    </div>

                    {/* Model Selection */}
                    <div className="app-model-selection">
                        <h2 className="app-section-title">
                            <span style={{ marginRight: '5px' }}>&#x2753;</span> Model Selection
                        </h2>
                        <div className="app-model-buttons">
                            <button
                                className={`app-model-button ${modelType === 'ensemble' ? 'app-model-button-selected' : ''}`}
                                onClick={() => handleModelSelect('ensemble')}
                                disabled={loading}
                            >
                                Ensemble
                            </button>
                            <button
                                className={`app-model-button ${modelType === 'random_forest' ? 'app-model-button-selected' : ''}`}
                                onClick={() => handleModelSelect('random_forest')}
                                disabled={loading}
                            >
                                Random Forest
                            </button>
                            <button
                                className={`app-model-button ${modelType === 'gradient_boost' ? 'app-model-button-selected' : ''}`}
                                onClick={() => handleModelSelect('gradient_boost')}
                                disabled={loading}
                            >
                                Gradient Boost
                            </button>
                            <button
                                className={`app-model-button ${modelType === 'ridge' ? 'app-model-button-selected' : ''}`}
                                onClick={() => handleModelSelect('ridge')}
                                disabled={loading}
                            >
                                Ridge Regression
                            </button>
                        </div>
                    </div>
                </div>

                {/* System Status */}
                <div className="app-system-status">
                    <h2 className="app-section-title">
                        <span style={{ marginRight: '5px' }}>&#x1F4CA;</span> System Status
                    </h2>
                    <p>Data Status: {dataStatus}</p>
                    <p>Model Status: {modelStatus}</p>
                    <p>Selected Model: {modelType}</p>
                    <p>Records Processed: {recordsProcessed}</p>
                    <div className="app-status-message">
                        <span>&#x1F680;</span> System initialized and ready
                    </div>
                </div>

                {/* Train Model Button */}
                <button
                    className="app-train-button"
                    onClick={handleSubmit}
                    disabled={loading || !file}
                >
                    {loading ? 'Training...' : 'Train Model'}
                </button>
            </main>

            {/* Footer */}
            <footer className="app-footer">
                <div className="app-footer-content">
                    <p>&copy; 2025 Cell Location Predictor</p>
                </div>
            </footer>
        </div>
    );
}

export default App;
