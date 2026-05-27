import os
import sys
import tempfile
import shutil
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
import torch
import numpy as np
from pymatgen.core import Structure
from groq import Groq
import httpx
import asyncio
sys.path.insert(0, '.')
from cgcnn.model import CrystalGraphConvNet
from cgcnn.data import CIFData, collate_pool
from torch.utils.data import DataLoader
from contextlib import asynccontextmanager
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await asyncio.wait_for(load_cache(), timeout=120.0)
    except Exception as e:
        print(f"Cache loading failed or timed out: {e}")
    yield

app = FastAPI(title="CGCNN Material Property Predictor", lifespan=lifespan)
# Cache storage
materials_cache = {}
groups_cache = []
cache_loaded = False
async def load_cache():
    global materials_cache, groups_cache, cache_loaded
    try:
        print("Loading materials cache...")
        async with httpx.AsyncClient(timeout=30.0) as client:
            url = f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/main"
            response = await client.get(url)
            data = response.json()
            groups_cache = sorted([item['path'] for item in data if item['type'] == 'directory'])
            print(f"Found {len(groups_cache)} groups")

            for group in groups_cache:
                materials = []
                next_url = f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/main/{group}?limit=1000"
    
                while next_url:
                    res = await client.get(next_url)
                    group_data = res.json()
        
                    if not group_data:
                        break
        
                    for item in group_data:
                         if item['path'].endswith('.cif'):
                            filename = item['path'].split('/')[-1]
                            mat_id = filename.split('_')[0]
                            formula = filename.replace('.cif', '').split('_', 1)[1] if '_' in filename else mat_id
                            materials.append({
                                "mat_id": mat_id,
                                "formula": formula,
                                "filename": filename,
                                "path": item['path']
                            })
        
                    # Parse next URL from link header
                    link_header = res.headers.get("link", "")
                    if 'rel="next"' in link_header:
                        next_url = link_header.split("<")[1].split(">")[0]
                    else:
                        next_url = None

                materials_cache[group] = sorted(materials, key=lambda x: x['formula'])
                print(f"Cached {len(materials)} materials for {group}")

        cache_loaded = True
        print("Cache loaded successfully!")
    except Exception as e:
        print(f"Cache loading failed: {e}")
from contextlib import asynccontextmanager

app = FastAPI(title="CGCNN Material Property Predictor", lifespan=lifespan)
# ── Groq Client ──────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
groq_client = Groq(api_key=GROQ_API_KEY)

# ── Property Config ───────────────────────────────────────
PROPERTY_CONFIG = {
"formation_energy": {
    "display_name": "Formation Energy",
    "unit": "eV/atom",
    "model_path": "models/formation_energy_model.pth.tar",
    "description": "Energy released when forming crystal from elements. Negative = stable.",
    "mae": "0.0906",
    "rmse": "0.1437",
    "r2": "0.986",
    "typical_min": -5,
    "typical_max": 3,
    "warning": None,
},
"energy_above_hull": {
    "display_name": "Energy Above Hull",
    "unit": "eV/atom",
    "model_path": "models/energy_above_hull_model.pth.tar",
    "description": "Thermodynamic stability. 0 = stable, >0.1 = unstable.",
    "mae": "0.0597",
    "rmse": "0.1241",
    "r2": "0.908",
    "typical_min": 0,
    "typical_max": 3,
    "warning": None,
},
"density": {
    "display_name": "Density",
    "unit": "g/cm³",
    "model_path": "models/density_model.pth.tar",
    "description": "Mass per unit volume of the crystal structure.",
    "mae": "0.1179",
    "rmse": "0.1855",
    "r2": "0.995",
    "typical_min": 0,
    "typical_max": 25,
    "warning": None,
},
"band_gap": {
    "display_name": "Band Gap",
    "unit": "eV",
    "model_path": "models/band_gap_model.pth.tar",
    "description": "Energy gap between valence and conduction bands.",
    "mae": "0.4624",
    "rmse": "0.6871",
    "r2": "0.818",
    "typical_min": 0,
    "typical_max": 10,
    "warning": "Trained on non-metals only. May be unreliable for metallic materials.",
},
"poisson_ratio": {
    "display_name": "Poisson Ratio",
    "unit": "",
    "model_path": "models/poisson_ratio_model.pth.tar",
    "description": "Ratio of transverse to axial strain under stress.",
    "mae": "0.0280",
    "rmse": "0.0414",
    "r2": "0.5625",
    "typical_min": 0,
    "typical_max": 0.5,
    "warning": "Trained on ~11,012 materials with elastic data only.",
},
"shear_modulus": {
    "display_name": "Shear Modulus",
    "unit": "GPa",
    "model_path": "models/shear_modulus_model.pth.tar",
    "description": "Resistance to shear deformation.",
    "mae": "8.2301",
    "rmse": "14.6073",
    "r2": "0.8816",
    "typical_min": 0,
    "typical_max": 500,
    "warning": "Trained on ~11,027 materials with elastic data only.",
},
"bulk_modulus": {
    "display_name": "Bulk Modulus",
    "unit": "GPa",
    "model_path": "models/bulk_modulus_model.pth.tar",
    "description": "Resistance to uniform compression.",
    "mae": "7.4043",
    "rmse": "14.4086",
    "r2": "0.9620",
    "typical_min": 0,
    "typical_max": 500,
    "warning": "Trained on ~11,027 materials with elastic data only.",
},
}

# ── Load Models ───────────────────────────────────────────
def load_model(path):
    checkpoint = torch.load(path, map_location='cpu')
    model_args = checkpoint['args']
    normalizer = checkpoint['normalizer']
    model = CrystalGraphConvNet(
        orig_atom_fea_len=92,
        nbr_fea_len=41,
        atom_fea_len=model_args['atom_fea_len'],
        n_conv=model_args['n_conv'],
        h_fea_len=model_args['h_fea_len'],
        n_h=model_args['n_h'],
    )
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, normalizer

print("Loading models...")
loaded_models = {}
for prop_key, config in PROPERTY_CONFIG.items():
    path = config['model_path']
    if os.path.exists(path):
        loaded_models[prop_key] = load_model(path)
        print(f"  ✓ {config['display_name']}")
    else:
        print(f"  ✗ {config['display_name']} not found")

# ── HTML ──────────────────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CGCNN Material Property Predictor</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script src="https://unpkg.com/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
     
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: 'Segoe UI', sans-serif; background: #f0f2f5; color: #333; }

        header {
            background: linear-gradient(135deg, #1a1a2e, #16213e, #0f3460);
            color: white; padding: 30px 20px; text-align: center;
        }
        header h1 { font-size: 2em; margin-bottom: 6px; }
        header p  { opacity: 0.85; }

        nav {
            display: flex; justify-content: center;
            background: #0f3460; gap: 5px; padding: 0 20px;
        }
        nav button {
            background: none; border: none; color: #aac4ff;
            padding: 14px 24px; cursor: pointer; font-size: 0.95em;
            border-bottom: 3px solid transparent; transition: all 0.2s;
        }
        nav button.active, nav button:hover {
            color: white; border-bottom: 3px solid #e94560;
        }

        .page { display: none; }
        .page.active { display: block; }

        /* ── PREDICT PAGE ── */
        #page-predict {
            display: none;
            max-width: 1400px;
            margin: 30px auto;
            padding: 0 20px;
        }
        #page-predict.active { display: block; }

        .top-grid {
            display: grid;
            grid-template-columns: 2fr 5fr;
            gap: 20px;
            margin-bottom: 20px;
        }

        .card {
            background: white; border-radius: 12px;
            padding: 24px; box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        }
        .card h2 { color: #0f3460; margin-bottom: 16px; font-size: 1.2em; }

        .upload-area {
            border: 2px dashed #aac4ff; border-radius: 8px;
            padding: 24px; text-align: center; cursor: pointer;
            transition: all 0.2s; background: #f8faff;
        }
        .upload-area:hover { border-color: #0f3460; background: #eef2ff; }
        .upload-area.has-file { border-color: #27ae60; background: #f0fff4; }

        input[type="text"] {
            width: 100%; padding: 10px; border: 1px solid #ddd;
            border-radius: 8px; font-size: 1em; margin-top: 6px;
        }

        .divider { text-align: center; margin: 14px 0; color: #aaa; font-size: 0.9em; }

        .btn {
            width: 100%; padding: 12px;
            background: linear-gradient(135deg, #0f3460, #e94560);
            color: white; border: none; border-radius: 8px;
            font-size: 1em; cursor: pointer; margin-top: 12px;
            transition: opacity 0.2s;
        }
        .btn:hover { opacity: 0.9; }
        .btn:disabled { opacity: 0.5; cursor: not-allowed; }

        label { font-weight: 600; color: #555; font-size: 0.9em; }

        /* 3D Viewer */
        #viewer-container {
            width: 100%;
            height: 450px;
            background: #0a0a0f;
            border-radius: 8px;
            position: relative;
            overflow: hidden;
        }

        #viewer-empty {
            position: absolute; inset: 0;
            display: flex; flex-direction: column;
            align-items: center; justify-content: center;
            color: #444; pointer-events: none;
        }

        #viewer-empty .icon { font-size: 48px; opacity: 0.3; margin-bottom: 10px; }
        #viewer-empty p { font-size: 0.85em; opacity: 0.5; }

        /* Results */
        .bottom-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 20px;
        }

        .results-grid {
            display: grid;
            grid-template-columns: 1fr 1fr 1fr;
            gap: 12px;
        }

        .result-card {
            background: #f8faff;
            border-left: 4px solid #0f3460;
            border-radius: 8px; padding: 12px;
        }
        .result-card .prop-name  { font-size: 0.8em; color: #777; margin-bottom: 2px; }
        .result-card .prop-value { font-size: 1.5em; font-weight: bold; color: #0f3460; }
        .result-card .prop-desc  { font-size: 0.75em; color: #999; margin-top: 4px; }
        .result-card .prop-warn  { font-size: 0.75em; color: #e67e22; margin-top: 4px; }

        .material-badge {
            background: #0f3460; color: white;
            padding: 4px 12px; border-radius: 20px; font-size: 0.85em;
            display: inline-block; margin-bottom: 14px;
        }

        .loading {
            display: none; text-align: center; padding: 30px; color: #0f3460;
        }
        .spinner {
            border: 3px solid #f0f0f0; border-top: 3px solid #0f3460;
            border-radius: 50%; width: 36px; height: 36px;
            animation: spin 0.8s linear infinite; margin: 0 auto 10px;
        }
        @keyframes spin { to { transform: rotate(360deg); } }

        .error-msg {
            background: #fff0f0; border-left: 4px solid #e94560;
            padding: 12px; border-radius: 8px; color: #c0392b;
        }

        /* LLM */
        .llm-card {
            background: linear-gradient(135deg, #f8faff, #fff);
            border-left: 4px solid #e94560;
        }
        .llm-text { line-height: 1.7; color: #444; font-size: 0.95em; }
        .llm-loading { color: #999; font-style: italic; font-size: 0.9em; }

        /* Charts */
        .charts-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 20px;
        }

        /* About page */
        .about-page { max-width: 900px; margin: 40px auto; padding: 0 20px; }
        .about-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
        .about-card {
            background: white; border-radius: 10px; padding: 20px;
            border-top: 4px solid #0f3460;
            box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        }
        .about-card h3 { color: #0f3460; margin-bottom: 8px; }
        .about-card p  { font-size: 0.9em; color: #666; line-height: 1.6; }
        .mae-badge {
            display: inline-block; background: #e8f4fd; color: #0f3460;
            padding: 3px 10px; border-radius: 12px;
            font-size: 0.8em; font-weight: bold; margin-top: 8px;
        }
        .stat-row { display: flex; gap: 16px; margin: 20px 0; }
        .stat-box {
            flex: 1; background: linear-gradient(135deg, #0f3460, #e94560);
            color: white; border-radius: 10px; padding: 18px; text-align: center;
        }
        .stat-box .num   { font-size: 2em; font-weight: bold; }
        .stat-box .label { font-size: 0.85em; opacity: 0.85; margin-top: 4px; }

        .pipeline {
            display: flex; align-items: center; justify-content: center;
            gap: 8px; flex-wrap: wrap; margin: 20px 0;
        }
        .pipeline-step {
            background: #0f3460; color: white;
            padding: 10px 16px; border-radius: 8px; font-size: 0.85em;
        }
        .pipeline-arrow { color: #0f3460; font-size: 1.4em; font-weight: bold; }

        @media (max-width: 768px) {
            .top-grid, .bottom-grid, .charts-grid, .about-grid, .results-grid {
                grid-template-columns: 1fr;
            }
        }
        /* Periodic Table */
        #periodic-table {
            overflow-x: auto;
            padding: 10px 0;
        }

        .pt-grid {
            display: grid;
            grid-template-columns: repeat(18, 1fr);
            gap: 3px;
            min-width: 700px;
        }

        .pt-cell {
            aspect-ratio: 1;
            border-radius: 4px;
            background: #dde3ed;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            font-size: 0.55em;
            color: #555;
            border: 1px solid #c5cdd9;
            transition: all 0.3s ease;
            position: relative;
            min-width: 32px;
        }

        .pt-cell.present {
            color: white;
            border-color: transparent;
            box-shadow: 0 2px 8px rgba(15,52,96,0.3);
        }

        .pt-cell .pt-symbol { font-weight: bold; font-size: 1.3em; }
        .pt-cell .pt-count  { font-size: 0.9em; opacity: 0.9; }
        .pt-cell.empty { background: transparent; border: none; }
    </style>
</head>
<body>

<header>
    <h1>🔬 CGCNN Material Property Predictor</h1>
    <p>Predict material properties from crystal structures using Graph Neural Networks</p>
</header>

<nav>
    <button class="active" onclick="showPage('predict', this)">⚗️ Predict</button>
    <button onclick="showPage('about', this)">📖 About</button>
</nav>

<!-- PREDICT PAGE -->
<div class="page active" id="page-predict">

    <!-- Top: Input + 3D Viewer -->
    <div class="top-grid">

        <!-- Input Card -->
        <div class="card">
            <h2>🔍 Predict Properties</h2>
            <div>
                <label>Upload CIF File</label>
                <div class="upload-area" id="uploadArea" onclick="document.getElementById('cifFile').click()">
                    <div style="font-size:2em">📁</div>
                    <strong>Click to upload a CIF file</strong>
                    <p style="color:#888; font-size:0.85em; margin-top:4px">Crystal Information File (.cif)</p>
                </div>
                <input type="file" id="cifFile" accept=".cif" style="display:none" onchange="updateUploadArea(this)">
            </div>

             

            <div class="divider">— OR —</div>

            <div>
                <label>Browse Materials</label>
                <select id="groupSelect" onchange="loadMaterials()"
                    style="width:100%; padding:10px; border:1px solid #ddd; border-radius:8px; margin-top:6px; font-size:1em">
                    <option value="">Select a group...</option>
                </select>
                <select id="materialSelect"
                    style="width:100%; padding:10px; border:1px solid #ddd; border-radius:8px; margin-top:8px; font-size:1em; display:none">
                    <option value="">Select a material...</option>
                </select>
            </div>

            <button class="btn" onclick="predict()" id="predictBtn">
                ⚡ Predict Properties
            </button>

            <div class="loading" id="loading">
                <div class="spinner"></div>
                <p>Analyzing crystal structure...</p>
            </div>

            <div id="inputError"></div>
        </div>

        <!-- 3D Viewer Card -->
        <div class="card" style="padding:16px; overflow:hidden">
            <h2 style="margin-bottom:12px">🧊 3D Crystal Structure</h2>
            <div id="viewer-container">
                <div id="viewer-empty">
                    <div class="icon">⬡</div>
                    <p>Upload a CIF file to view structure</p>
                </div>
            </div>
        </div>

    </div>

    <!-- Results hidden until prediction -->
    <div id="results-section" style="display:none">

        <!-- Bottom: Results + LLM -->
        <div class="bottom-grid">

            <!-- Results Card -->
            <div class="card">
                <h2>📊 Prediction Results</h2>
                <div id="material-info"></div>
                <div class="results-grid" id="results-grid"></div>
            </div>

            <!-- LLM Explanation -->
            <div class="card llm-card">
                <h2>🤖 AI Explanation</h2>
                <div id="llm-text" class="llm-text">
                    <span class="llm-loading">Generating explanation...</span>
                </div>
            </div>

        </div>

         <!-- Periodic Table -->
        <div class="card" style="margin-bottom:20px">
            <h2>⚛️ Elemental Composition</h2>
            <div id="periodic-table"></div>
        </div>

    </div>
</div>

<!-- ABOUT PAGE -->
<div class="page" id="page-about">
    <div class="about-page">

        <div class="card" style="margin-bottom:20px">
            <h2 style="color:#0f3460; margin-bottom:12px">🧠 About CGCNN</h2>
            <p style="color:#666; line-height:1.7; margin-bottom:16px">
                The <strong>Crystal Graph Convolutional Neural Network (CGCNN)</strong> learns material
                properties directly from crystal structures. Crystals are represented as graphs where
                atoms are nodes and bonds are edges. Developed by Tian Xie and Jeffrey Grossman at MIT.
            </p>
            <div class="pipeline">
                <div class="pipeline-step">📄 CIF File</div>
                <div class="pipeline-arrow">→</div>
                <div class="pipeline-step">🕸️ Crystal Graph</div>
                <div class="pipeline-arrow">→</div>
                <div class="pipeline-step">🔄 Graph Convolutions</div>
                <div class="pipeline-arrow">→</div>
                <div class="pipeline-step">🔢 Pooling</div>
                <div class="pipeline-arrow">→</div>
                <div class="pipeline-step">📊 Property</div>
            </div>
            <div class="stat-row">
                <div class="stat-box"><div class="num">60K</div><div class="label">Training Structures</div></div>
                <div class="stat-box"><div class="num">7</div><div class="label">Trained Models</div></div>
                <div class="stat-box"><div class="num">4</div><div class="label">Conv Layers</div></div>
            </div>
        </div>

        <div class="card" style="margin-bottom:20px">
            <h2 style="color:#0f3460; margin-bottom:16px">📊 Trained Models</h2>
            <div class="about-grid" id="about-models"></div>
        </div>
        <div class="card">
            <h2 style="color:#0f3460; margin-bottom:12px">📚 Reference</h2>
            <p style="color:#666; line-height:1.7">
                Xie, T., & Grossman, J. C. (2018). <em>Crystal Graph Convolutional Neural Networks
                for an Accurate and Interpretable Prediction of Material Properties.</em>
                Physical Review Letters, 120(14), 145301.
            </p>
            <p style="margin-top:10px; color:#666">
                Training data from the <strong>Materials Project</strong> database.
            </p>
        <p style="margin-top:12px; color:#666; font-size:0.9em">
    Built as a 2nd year engineering project at <a href="https://ngit.ac.in/" target="_blank" style="color:#0f3460; text-decoration:none; font-weight:600">Neil Gogte Institute of Technology</a>.
</p>
        </div>

    </div>
</div>

<script>
// ─────────────────────────────────────────────
//  PROPERTY CONFIG (mirrors backend)
// ─────────────────────────────────────────────
const PROP_CONFIG = PROPERTY_CONFIG_JSON;

// ─────────────────────────────────────────────
//  PAGE NAV
// ─────────────────────────────────────────────
function showPage(name, btn) {
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
    document.getElementById('page-' + name).classList.add('active');
    if (btn) btn.classList.add('active');
}

// ─────────────────────────────────────────────
//  BUILD ABOUT PAGE
// ─────────────────────────────────────────────
function buildAbout() {
    const container = document.getElementById('about-models');
    const icons = {
        formation_energy: '⚡', energy_above_hull: '🔺',
        density: '⚖️', band_gap: '💡',
        poisson_ratio: '🔧', shear_modulus: '🔨', bulk_modulus: '💪'
    };
    for (const [key, cfg] of Object.entries(PROP_CONFIG)) {
        container.innerHTML += `
            <div class="about-card">
                <h3>${icons[key] || '🔬'} ${cfg.display_name}</h3>
                <p>${cfg.description}</p>
                <span class="mae-badge">MAE: ${cfg.mae} ${cfg.unit}</span>
                <span class="mae-badge" style="background:#e8f4fd; color:#2980b9; margin-left:4px">RMSE: ${cfg.rmse} ${cfg.unit}</span>
                <span class="mae-badge" style="background:#eafaf1; color:#27ae60; margin-left:4px">R²: ${cfg.r2}</span>
            </div>`;
    }
}
buildAbout();

// ─────────────────────────────────────────────
//  UPLOAD AREA
// ─────────────────────────────────────────────
function updateUploadArea(input) {
    const area = document.getElementById('uploadArea');
    if (input.files[0]) {
        area.classList.add('has-file');
        area.innerHTML = `<div style="font-size:2em">✅</div>
            <strong>${input.files[0].name}</strong>
            <p style="color:#888;font-size:0.85em">Click to change</p>`;
        loadCIFViewer(input.files[0]);
    }
}

// ─────────────────────────────────────────────
//  PREDICT
// ─────────────────────────────────────────────
async function predict() {
    const file = document.getElementById('cifFile').files[0];
    const matSelectVal = document.getElementById('materialSelect').value;

    if (!file && !matSelectVal) {
        document.getElementById('inputError').innerHTML =
            '<div class="error-msg" style="margin-top:10px">⚠️ Please upload a CIF file or select a material</div>';
        return;
    }

    document.getElementById('inputError').innerHTML = '';
    document.getElementById('loading').style.display = 'block';
    document.getElementById('predictBtn').disabled = true;
    document.getElementById('results-section').style.display = 'none';

    // Browse selection
    if (matSelectVal && !file) {
        const mat = JSON.parse(matSelectVal);
        try {
            const response = await fetch(`/browse/fetch/${document.getElementById('groupSelect').value}/${mat.filename}`);
            const data = await response.json();

            document.getElementById('loading').style.display = 'none';
            document.getElementById('predictBtn').disabled = false;

            if (data.error) {
                document.getElementById('inputError').innerHTML =
                    `<div class="error-msg" style="margin-top:10px">❌ ${data.error}</div>`;
                return;
            }

            displayResults(data);
            if (data.structure) displayStructure(data.structure, mat.filename);
        } catch(e) {
            document.getElementById('loading').style.display = 'none';
            document.getElementById('predictBtn').disabled = false;
            document.getElementById('inputError').innerHTML =
                `<div class="error-msg" style="margin-top:10px">❌ ${e.message}</div>`;
        }
        return;
    }

    // CIF file upload
    const formData = new FormData();
    if (file) formData.append('file', file);

    try {
        const response = await fetch('/predict', { method: 'POST', body: formData });
        const data = await response.json();

        document.getElementById('loading').style.display = 'none';
        document.getElementById('predictBtn').disabled = false;

        if (data.error) {
            document.getElementById('inputError').innerHTML =
                `<div class="error-msg" style="margin-top:10px">❌ ${data.error}</div>`;
            return;
        }

        displayResults(data);

    } catch(e) {
        document.getElementById('loading').style.display = 'none';
        document.getElementById('predictBtn').disabled = false;
        document.getElementById('inputError').innerHTML =
            `<div class="error-msg" style="margin-top:10px">❌ Network error: ${e.message}</div>`;
    }
}

// ─────────────────────────────────────────────
//  DISPLAY RESULTS
// ─────────────────────────────────────────────
function displayResults(data) {
    document.getElementById('results-section').style.display = 'block';

    // Material info
    document.getElementById('material-info').innerHTML =
        `<span class="material-badge">${data.crystal_name}</span>
         <span style="margin-left:8px; color:#bbb; font-size:0.85em">${data.material_id}</span>`;

    // Result cards
    let cardsHTML = '';
    for (const [key, pred] of Object.entries(data.predictions)) {
        if (pred.error) continue;
        const cfg = PROP_CONFIG[key];
const mae = parseFloat(cfg.mae);
// Clamp band gap to 0
if (key === 'band_gap' && parseFloat(pred.value) < 0) {
    pred.value = '0.0000';
}

cardsHTML += `
    <div class="result-card">
        <div class="prop-name">${pred.display_name}</div>
        <div class="prop-value">${pred.value} <span style="font-size:0.5em;color:#999">${pred.unit}</span></div>
        <div class="prop-desc">${pred.description}</div>
        <div style="font-size:0.75em; color:#27ae60; margin-top:4px">± ${cfg.mae} ${pred.unit} MAE</div>
        ${pred.warning ? `<div class="prop-warn">⚠️ ${pred.warning}</div>` : ''}
    </div>`;
    }
    document.getElementById('results-grid').innerHTML = cardsHTML;

    // Periodic Table
    if (data.structure) {
        buildPeriodicTable(data.structure.species);
    } else {
        const matches = (data.crystal_name || '').match(/[A-Z][a-z]?/g) || [];
        buildPeriodicTable(matches);
    }

    // LLM
    fetchExplanation(data);

    // Viewer for MP ID
    if (data.structure) {
        displayStructure(data.structure, data.material_id);
    }
}


// ─────────────────────────────────────────────
//  LLM EXPLANATION
// ─────────────────────────────────────────────
async function fetchExplanation(data) {
    document.getElementById('llm-text').innerHTML =
        '<span class="llm-loading">🤖 Generating AI explanation...</span>';

    try {
        const response = await fetch('/explain', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });
        const result = await response.json();
        document.getElementById('llm-text').innerHTML = result.explanation;
    } catch(e) {
        document.getElementById('llm-text').innerHTML =
            '<span style="color:#999">Could not generate explanation.</span>';
    }
}

// ─────────────────────────────────────────────
//  3D VIEWER
// ─────────────────────────────────────────────
let scene, camera, renderer, controls;
let atomMeshes = [], bondMeshes = [], boxLines = [];
let viewerInitialized = false;

const ELEMENT_COLORS = {
    'H':[1,1,1],'C':[0.25,0.25,0.25],'N':[0.2,0.4,1],'O':[1,0.15,0.15],
    'Fe':[0.9,0.4,0.1],'Au':[1,0.85,0],'Ag':[0.8,0.8,0.8],'Cu':[0.8,0.45,0.15],
    'Al':[0.7,0.7,0.75],'Si':[0.6,0.6,0.4],'Ti':[0.55,0.55,0.65],
    'Na':[0.5,0,0.9],'Ca':[0.4,0.8,0.4],'Mg':[0.2,0.75,0.2],
    'S':[1,0.95,0.1],'P':[1,0.5,0],'Cl':[0.15,0.85,0.15],
};

const COVALENT_RADII = {
    'H':0.31,'C':0.77,'N':0.75,'O':0.66,'F':0.64,'Na':1.66,'Mg':1.41,
    'Al':1.21,'Si':1.11,'P':1.07,'S':1.05,'Cl':1.02,'K':2.03,'Ca':1.76,
    'Ti':1.60,'Fe':1.52,'Co':1.50,'Ni':1.24,'Cu':1.32,'Zn':1.22,
    'Ag':1.45,'Au':1.36,'Pb':1.46,
};

function getColor(el) { return ELEMENT_COLORS[el] || [0.5,0.78,1.0]; }
function getRadius(el) { return (COVALENT_RADII[el] || 1.4) * 0.45; }
function bondCutoff(e1, e2) {
    return ((COVALENT_RADII[e1]||1.4) + (COVALENT_RADII[e2]||1.4)) * 1.25;
}
function dist3(a,b) {
    return Math.sqrt((a[0]-b[0])**2+(a[1]-b[1])**2+(a[2]-b[2])**2);
}
function calcCenter(coords) {
    const c=[0,0,0];
    for(const p of coords){c[0]+=p[0];c[1]+=p[1];c[2]+=p[2];}
    return c.map(v=>v/coords.length);
}

function initViewer() {
    const container = document.getElementById('viewer-container');
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0a0a0f);

    camera = new THREE.PerspectiveCamera(45, container.offsetWidth/container.offsetHeight, 0.1, 2000);
    camera.position.set(15,12,22);

    renderer = new THREE.WebGLRenderer({antialias:true});
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.setSize(container.offsetWidth, container.offsetHeight);
    container.appendChild(renderer.domElement);

    scene.add(new THREE.AmbientLight(0xffffff, 0.6));
    const key = new THREE.DirectionalLight(0xffffff, 0.9);
    key.position.set(8,16,10); scene.add(key);
    const fill = new THREE.DirectionalLight(0x8ab4f8, 0.4);
    fill.position.set(-10,-5,-8); scene.add(fill);

    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.autoRotate = true;
    controls.autoRotateSpeed = 1.2;

    viewerInitialized = true;

    function animate() {
        requestAnimationFrame(animate);
        controls.update();
        renderer.render(scene,camera);
    }
    animate();

    window.addEventListener('resize', () => {
        camera.aspect = container.offsetWidth/container.offsetHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(container.offsetWidth, container.offsetHeight);
    });
}

function clearScene() {
    [...atomMeshes,...bondMeshes,...boxLines].forEach(o=>scene.remove(o));
    atomMeshes=[]; bondMeshes=[]; boxLines=[];
}

function displayStructure(data, filename) {
    if (!viewerInitialized) initViewer();
    document.getElementById('viewer-empty').style.display = 'none';
    clearScene();

    const {species, coords, lattice} = data;
    const center = calcCenter(coords);

    // Atoms
    for (let i=0; i<species.length; i++) {
        const el=species[i], col=getColor(el), rad=getRadius(el);
        const geo = new THREE.SphereGeometry(rad,24,24);
        const mat = new THREE.MeshPhongMaterial({
            color: new THREE.Color(col[0],col[1],col[2]), shininess:60
        });
        const mesh = new THREE.Mesh(geo,mat);
        mesh.position.set(coords[i][0]-center[0], coords[i][1]-center[1], coords[i][2]-center[2]);
        scene.add(mesh); atomMeshes.push(mesh);

        // Add atom label
        const canvas = document.createElement('canvas');
        canvas.width = 128; canvas.height = 128;
        const ctx = canvas.getContext('2d');
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 52px Arial';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(el, 64, 64);
        const tex = new THREE.CanvasTexture(canvas);
        const spriteMat = new THREE.SpriteMaterial({map:tex, transparent:true, depthTest:false});
        const sprite = new THREE.Sprite(spriteMat);
        sprite.scale.set(0.8, 0.8, 0.8);
        sprite.position.set(coords[i][0]-center[0], coords[i][1]-center[1]+rad+0.3, coords[i][2]-center[2]);
        scene.add(sprite);
        atomMeshes.push(sprite);
    }

    // Bonds
    for (let i=0;i<species.length;i++) {
        for (let j=i+1;j<species.length;j++) {
            const d=dist3(coords[i],coords[j]);
            if (d>0.4 && d<bondCutoff(species[i],species[j])) {
                const p1=[coords[i][0]-center[0],coords[i][1]-center[1],coords[i][2]-center[2]];
                const p2=[coords[j][0]-center[0],coords[j][1]-center[1],coords[j][2]-center[2]];
                const v1=new THREE.Vector3(...p1), v2=new THREE.Vector3(...p2);
                const dir=new THREE.Vector3().subVectors(v2,v1);
                const len=dir.length();
                const geo=new THREE.CylinderGeometry(0.08,0.08,len,8,1);
                const mat=new THREE.MeshPhongMaterial({color:0x888899,shininess:30});
                const cyl=new THREE.Mesh(geo,mat);
                cyl.position.copy(new THREE.Vector3().addVectors(v1,v2).multiplyScalar(0.5));
                cyl.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),dir.normalize());
                scene.add(cyl); bondMeshes.push(cyl);
            }
        }
    }

    

    // Fit camera
    let maxR=0;
    for(const c of coords){const d=dist3(c,center);if(d>maxR)maxR=d;}
    const dist=Math.max(maxR*2.8,8);
    camera.position.set(dist,dist*0.7,dist);
    controls.target.set(0,0,0); controls.update();
}

async function loadCIFViewer(file) {
    const formData = new FormData();
    formData.append('cif_file', file);
    try {
        const res = await fetch('/upload-cif', {method:'POST', body:formData});
        const data = await res.json();
        if (data.success) displayStructure(data.structure, data.filename);
    } catch(e) { console.error('Viewer error:', e); }
}

// Init viewer on load
window.onload = () => initViewer();
// ─────────────────────────────────────────────
//  PERIODIC TABLE
// ─────────────────────────────────────────────

// Standard periodic table layout [symbol, group, period]
const PT_LAYOUT = [
    ['H',1,1],['He',18,1],
    ['Li',1,2],['Be',2,2],['B',13,2],['C',14,2],['N',15,2],['O',16,2],['F',17,2],['Ne',18,2],
    ['Na',1,3],['Mg',2,3],['Al',13,3],['Si',14,3],['P',15,3],['S',16,3],['Cl',17,3],['Ar',18,3],
    ['K',1,4],['Ca',2,4],['Sc',3,4],['Ti',4,4],['V',5,4],['Cr',6,4],['Mn',7,4],['Fe',8,4],
    ['Co',9,4],['Ni',10,4],['Cu',11,4],['Zn',12,4],['Ga',13,4],['Ge',14,4],['As',15,4],
    ['Se',16,4],['Br',17,4],['Kr',18,4],
    ['Rb',1,5],['Sr',2,5],['Y',3,5],['Zr',4,5],['Nb',5,5],['Mo',6,5],['Tc',7,5],['Ru',8,5],
    ['Rh',9,5],['Pd',10,5],['Ag',11,5],['Cd',12,5],['In',13,5],['Sn',14,5],['Sb',15,5],
    ['Te',16,5],['I',17,5],['Xe',18,5],
    ['Cs',1,6],['Ba',2,6],['La',3,6],['Hf',4,6],['Ta',5,6],['W',6,6],['Re',7,6],['Os',8,6],
    ['Ir',9,6],['Pt',10,6],['Au',11,6],['Hg',12,6],['Tl',13,6],['Pb',14,6],['Bi',15,6],
    ['Po',16,6],['At',17,6],['Rn',18,6],
    ['Fr',1,7],['Ra',2,7],['Ac',3,7],['Rf',4,7],['Db',5,7],['Sg',6,7],['Bh',7,7],['Hs',8,7],
    ['Mt',9,7],['Ds',10,7],['Rg',11,7],['Cn',12,7],['Nh',13,7],['Fl',14,7],['Mc',15,7],
    ['Lv',16,7],['Ts',17,7],['Og',18,7],
    // Lanthanides (period 8 = row 9 in display)
    ['Ce',4,8],['Pr',5,8],['Nd',6,8],['Pm',7,8],['Sm',8,8],['Eu',9,8],['Gd',10,8],
    ['Tb',11,8],['Dy',12,8],['Ho',13,8],['Er',14,8],['Tm',15,8],['Yb',16,8],['Lu',17,8],
    // Actinides (period 9 = row 10 in display)
    ['Th',4,9],['Pa',5,9],['U',6,9],['Np',7,9],['Pu',8,9],['Am',9,9],['Cm',10,9],
    ['Bk',11,9],['Cf',12,9],['Es',13,9],['Fm',14,9],['Md',15,9],['No',16,9],['Lr',17,9],
];

function buildPeriodicTable(species) {
    // Count elements
    const counts = {};
    for (const el of species) {
        counts[el] = (counts[el] || 0) + 1;
    }
    const maxCount = Math.max(...Object.values(counts));

    // Build grid (18 cols x 10 rows)
    const grid = {};
    for (const [sym, group, period] of PT_LAYOUT) {
        const row = period <= 7 ? period : period + 1; // gap for lanthanides/actinides
        grid[`${row}-${group}`] = sym;
    }

    // Render
    const container = document.getElementById('periodic-table');
    const totalRows = 10;
    const totalCols = 18;

    let html = '<div class="pt-grid">';

    for (let row = 1; row <= totalRows; row++) {
        for (let col = 1; col <= totalCols; col++) {
            const sym = grid[`${row}-${col}`];
            if (!sym) {
                html += '<div class="pt-cell empty"></div>';
                continue;
            }

            const count = counts[sym] || 0;
            if (count > 0) {
                // Color intensity based on count
                const intensity = count / maxCount;
                const r = Math.round(20 + intensity * 220);
                const g = Math.round(80 * (1 - intensity));
                const b = Math.round(180 * (1 - intensity));
                const bg = `rgb(${r},${g},${b})`;
                html += `<div class="pt-cell present" style="background:${bg}" title="${sym}: ${count} atom${count>1?'s':''}">
                    <span class="pt-symbol">${sym}</span>
                    <span class="pt-count">×${count}</span>
                </div>`;
            } else {
                html += `<div class="pt-cell" title="${sym}">
                    <span class="pt-symbol" style="color:#555; font-weight:600">${sym}</span>
                </div>`;
            }
        }
    }

    html += '</div>';
    container.innerHTML = html;
function extractElements(data) {
    const name = data.crystal_name || '';
    const matches = name.match(/[A-Z][a-z]?/g) || [];
    return matches;
}
}
// ─────────────────────────────────────────────
//  BROWSE MATERIALS
// ─────────────────────────────────────────────
async function loadGroups() {
    const response = await fetch('/browse/groups');
    const data = await response.json();
    const select = document.getElementById('groupSelect');
    for (const group of data.groups) {
        const option = document.createElement('option');
        option.value = group;
        option.textContent = group.charAt(0).toUpperCase() + group.slice(1).replace('_', ' ');
        select.appendChild(option);
    }
}

async function loadMaterials() {
    const group = document.getElementById('groupSelect').value;
    const matSelect = document.getElementById('materialSelect');

    if (!group) {
        matSelect.style.display = 'none';
        return;
    }

    matSelect.style.display = 'block';
    matSelect.innerHTML = '<option value="">Loading...</option>';

    const response = await fetch(`/browse/materials/${group}`);
    const data = await response.json();

    matSelect.innerHTML = '<option value="">Select a material...</option>';
    for (const mat of data.materials) {
        const option = document.createElement('option');
        option.value = JSON.stringify(mat);
        option.textContent = `${mat.formula} (${mat.mat_id})`;
        matSelect.appendChild(option);
    }
}

// Load groups on page load
window.onload = () => {
    initViewer();
    loadGroups();
};
</script>
</body>
</html>
"""

# ── Inject config into HTML ───────────────────────────────
import json
HTML_FINAL = HTML.replace(
    'PROPERTY_CONFIG_JSON',
    json.dumps({k: {
        "display_name": v["display_name"],
        "unit": v["unit"],
        "typical_min": v["typical_min"],
        "typical_max": v["typical_max"],
        "mae": v["mae"],
        "rmse": v["rmse"],
        "r2": v["r2"],
        "description": v["description"],
    } for k, v in PROPERTY_CONFIG.items()})
)

# ── Routes ────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_FINAL

@app.post("/predict")
async def predict(file: UploadFile = File(None), mp_id: str = Form(None)):
    try:
        crystal_name = None
        structure_data = None

        if file:
            contents = await file.read()
            for line in contents.decode('utf-8', errors='ignore').splitlines():
                if '_chemical_formula_structural' in line:
                    crystal_name = line.split()[-1].strip()
                    break
                elif '_chemical_formula_sum' in line:
                    crystal_name = line.split("'")[1].strip() if "'" in line else line.split()[-1].strip()

            with tempfile.NamedTemporaryFile(suffix='.cif', delete=False) as tmp:
                tmp.write(contents)
                tmp_path = tmp.name
            try:
                structure = Structure.from_file(tmp_path)
            finally:
                os.unlink(tmp_path)
            material_id = file.filename.replace('.cif', '')
            crystal_name = crystal_name or structure.formula
            structure_data = {
                'lattice': structure.lattice.matrix.tolist(),
                'species': [site.specie.symbol for site in structure],
                'coords': [site.coords.tolist() for site in structure],
            }

        elif mp_id:
            from mp_api.client import MPRester
            with MPRester() as mpr:
                structure = mpr.get_structure_by_material_id(mp_id)
                docs = mpr.summary.search(
                    material_ids=[mp_id],
                    fields=["material_id", "formula_pretty"]
                )
                crystal_name = docs[0].formula_pretty if docs else mp_id
            material_id = mp_id

            structure_data = {
                'lattice': structure.lattice.matrix.tolist(),
                'species': [site.specie.symbol for site in structure],
                'coords': [site.coords.tolist() for site in structure],
            }
        else:
            return {"error": "Please upload a CIF file or enter a Materials Project ID"}

        with tempfile.TemporaryDirectory() as tmpdir:
            cif_path = os.path.join(tmpdir, f"{material_id}.cif")
            structure.to(fmt='cif', filename=cif_path)

            with open(os.path.join(tmpdir, 'id_prop.csv'), 'w') as f:
                f.write(f"{material_id},0\n")

            shutil.copy('data/atom_init.json', os.path.join(tmpdir, 'atom_init.json'))

            predictions = {}
            for prop_key, (model, normalizer) in loaded_models.items():
                cfg = PROPERTY_CONFIG[prop_key]
                try:
                    dataset = CIFData(tmpdir)
                    loader = DataLoader(dataset, batch_size=1, collate_fn=collate_pool)
                    for input_data, _, _ in loader:
                        with torch.no_grad():
                            output = model(*input_data)
                            val = output.item() * normalizer['std'] + normalizer['mean']
                            predictions[prop_key] = {
                                "value": f"{val:.4f}",
                                "display_name": cfg['display_name'],
                                "unit": cfg['unit'],
                                "description": cfg['description'],
                                "warning": cfg['warning'],
                            }
                except Exception as e:
                    predictions[prop_key] = {"error": str(e)}

        return {
            "material_id": material_id,
            "crystal_name": crystal_name or material_id,
            "predictions": predictions,
            "structure": structure_data,
        }

    except Exception as e:
        return {"error": str(e)}


@app.post("/explain")
async def explain(data: dict):
    try:
        # Extract raw values
        preds = {k: float(v['value']) for k, v in data['predictions'].items() if 'value' in v}

        # Sanitize and enrich
        bg = max(0, preds.get('band_gap', 0))
        bg_type = "metal" if bg < 0.1 else "semiconductor" if bg < 3.0 else "insulator"
        stability = "stable" if preds.get('energy_above_hull', 1) < 0.05 else "metastable" if preds.get('energy_above_hull', 1) < 0.1 else "unstable"
        pugh_ratio = preds.get('shear_modulus', 0) / preds.get('bulk_modulus', 1) if preds.get('bulk_modulus', 0) > 0 else 0
        mechanical = "brittle" if pugh_ratio > 0.57 else "ductile"

        pred_summary = f"""
- Formation Energy: {preds.get('formation_energy', 0):.4f} eV/atom
- Energy Above Hull: {preds.get('energy_above_hull', 0):.4f} eV/atom ({stability})
- Band Gap: {bg:.4f} eV ({bg_type})
- Density: {preds.get('density', 0):.4f} g/cm³
- Bulk Modulus: {preds.get('bulk_modulus', 0):.2f} GPa
- Shear Modulus: {preds.get('shear_modulus', 0):.2f} GPa
- Poisson Ratio: {preds.get('poisson_ratio', 0):.4f}
- Mechanical Nature: likely {mechanical} (Pugh ratio: {pugh_ratio:.2f})"""

        prompt = fprompt = fprompt = f"""You are explaining material properties to a science student in simple but informative terms. 
        Give a clear explanation in 4-5 sentences. Avoid heavy jargon but include key numbers to support your points.
        Material: {data['crystal_name']}
        Properties:{pred_summary}
        Explain:
        1. Whether this material is stable and what that means practically
        2. Whether it is a metal, semiconductor or insulator and what that implies
        3. Its mechanical strength — is it hard, soft, brittle or tough
        4. One or two realistic applications based on its properties
        Be informative but conversational. Include the actual predicted values to support your points. Always complete your sentences and finish the explanation fully within 5 to 8 sentences maximum."""
        response = groq_client.chat.completions.create(
           model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500,
        )
        explanation = response.choices[0].message.content
        return {"explanation": explanation}

    except Exception as e:
        return {"explanation": f"Could not generate explanation: {str(e)}"}


HF_DATASET = "PranayMGoud/cgcnn-cif-files"

@app.get("/browse/groups")
async def get_groups():
    if cache_loaded:
        # Replace oxides_1 and oxides_2 with single "oxides" entry
        groups = [g for g in groups_cache if g not in ("oxides_1", "oxides_2")]
        if "oxides_1" in groups_cache or "oxides_2" in groups_cache:
            groups.append("oxides")
        return {"groups": sorted(groups)}
    # Fallback to live fetch if cache not ready
    try:
        url = f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/main"
        async with httpx.AsyncClient() as client:
            response = await client.get(url)
            data = response.json()
        groups = [item['path'] for item in data if item['type'] == 'directory']
        groups = [g for g in groups if g not in ("oxides_1", "oxides_2")]
        groups.append("oxides")
        return {"groups": sorted(groups)}
    except Exception as e:
        return {"error": str(e)}

@app.get("/browse/materials/{group}")
async def get_materials(group: str):
    if cache_loaded:
        if group == "oxides":
            # Merge both oxides folders
            combined = materials_cache.get("oxides_1", []) + materials_cache.get("oxides_2", [])
            return {"materials": sorted(combined, key=lambda x: x['formula'])}
        if group in materials_cache:
            return {"materials": materials_cache[group]}
    # Fallback to live fetch if cache not ready
    try:
        if group == "oxides":
            # Fetch both folders and merge
            materials = []
            for folder in ("oxides_1", "oxides_2"):
                url = f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/main/{folder}"
                async with httpx.AsyncClient() as client:
                    response = await client.get(url)
                    data = response.json()
                for item in data:
                    if item['path'].endswith('.cif'):
                        filename = item['path'].split('/')[-1]
                        mat_id = filename.split('_')[0]
                        formula = filename.replace('.cif', '').split('_', 1)[1] if '_' in filename else mat_id
                        materials.append({
                            "mat_id": mat_id,
                            "formula": formula,
                            "filename": filename,
                            "path": item['path']
                        })
            return {"materials": sorted(materials, key=lambda x: x['formula'])}
        url = f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/main/{group}"
        async with httpx.AsyncClient() as client:
            response = await client.get(url)
            data = response.json()
        materials = []
        for item in data:
            if item['path'].endswith('.cif'):
                filename = item['path'].split('/')[-1]
                mat_id = filename.split('_')[0]
                formula = filename.replace('.cif', '').split('_', 1)[1] if '_' in filename else mat_id
                materials.append({
                    "mat_id": mat_id,
                    "formula": formula,
                    "filename": filename,
                    "path": item['path']
                })
        return {"materials": sorted(materials, key=lambda x: x['formula'])}
    except Exception as e:
        return {"error": str(e)}
@app.get("/browse/fetch/{group}/{filename}")
async def fetch_cif(group: str, filename: str):
    # Resolve virtual oxides group to actual folder
    if group == "oxides":
        ox1 = materials_cache.get("oxides_1", [])
        group = "oxides_1" if any(m["filename"] == filename for m in ox1) else "oxides_2"
    
    try:
        url = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main/{group}/{filename}"
        # ... rest unchanged
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            response = await client.get(url)
            if response.status_code != 200:
                return {"error": f"Failed to fetch CIF file: {response.status_code}"}
            cif_content = response.content
            if len(cif_content) == 0:
                return {"error": "Downloaded file is empty"}

        # Parse crystal name from CIF content
        crystal_name = None
        for line in cif_content.decode('utf-8', errors='ignore').splitlines():
            if '_chemical_formula_structural' in line:
                crystal_name = line.split()[-1].strip()
                break
            elif '_chemical_formula_sum' in line:
                crystal_name = line.split("'")[1].strip() if "'" in line else line.split()[-1].strip()

        # Write to temp file and parse
        with tempfile.NamedTemporaryFile(suffix='.cif', delete=False, mode='wb') as tmp:
            tmp.write(cif_content)
            tmp_path = tmp.name

        try:
            from pymatgen.io.cif import CifParser
            parser = CifParser(tmp_path, occupancy_tolerance=2.0)
            structures = parser.parse_structures(primitive=False)
            if not structures:
                return {"error": "Could not parse CIF file"}
            structure = structures[0]
        finally:
            os.unlink(tmp_path)

        mat_id = filename.split('_')[0]
        crystal_name = crystal_name or structure.formula

        structure_data = {
            'lattice': structure.lattice.matrix.tolist(),
            'species': [site.specie.symbol for site in structure],
            'coords': [site.coords.tolist() for site in structure],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            cif_path = os.path.join(tmpdir, f"{mat_id}.cif")
            structure.to(fmt='cif', filename=cif_path)
            with open(os.path.join(tmpdir, 'id_prop.csv'), 'w') as f:
                f.write(f"{mat_id},0\n")
            shutil.copy('data/atom_init.json', os.path.join(tmpdir, 'atom_init.json'))

            predictions = {}
            for prop_key, (model, normalizer) in loaded_models.items():
                cfg = PROPERTY_CONFIG[prop_key]
                try:
                    dataset = CIFData(tmpdir)
                    loader = DataLoader(dataset, batch_size=1, collate_fn=collate_pool)
                    for input_data, _, _ in loader:
                        with torch.no_grad():
                            output = model(*input_data)
                            val = output.item() * normalizer['std'] + normalizer['mean']
                            predictions[prop_key] = {
                                "value": f"{val:.4f}",
                                "display_name": cfg['display_name'],
                                "unit": cfg['unit'],
                                "description": cfg['description'],
                                "warning": cfg['warning'],
                            }
                except Exception as e:
                    predictions[prop_key] = {"error": str(e)}

        return {
            "material_id": mat_id,
            "crystal_name": crystal_name,
            "predictions": predictions,
            "structure": structure_data,
        }

    except Exception as e:
        return {"error": str(e)}

httpx

@app.post("/upload-cif")
async def upload_cif(cif_file: UploadFile = File(...)):
    try:
        contents = await cif_file.read()
        with tempfile.NamedTemporaryFile(suffix='.cif', delete=False) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        try:
            structure = Structure.from_file(tmp_path)
        finally:
            os.unlink(tmp_path)

        return JSONResponse({
            'success': True,
            'structure': {
                'lattice': structure.lattice.matrix.tolist(),
                'species': [site.specie.symbol for site in structure],
                'coords': [site.coords.tolist() for site in structure],
            },
            'filename': cif_file.filename
        })

    except Exception as e:
        return JSONResponse({'success': False, 'error': str(e)}, status_code=400)