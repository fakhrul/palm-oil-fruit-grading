# Oil Palm Fruit Grading System - Conda Setup Guide

## 🚀 Quick Start with Conda

### 1. Create Conda Environment
```bash
cd C:\Programming\FgvOilPalmFruitGrading
conda env create -f environment.yml
```

### 2. Activate Environment
```bash
conda activate palm-oil-grader
```

### 3. Test Roboflow Connection (IMPORTANT!)
```bash
python test_roboflow.py
```
**This will download the real palm oil model from Roboflow**

### 4. Run the Application
```bash
python app.py
```
**Look for "Real Model: ✅" in the startup messages**

### 5. Open in Browser
```
http://localhost:5000
```

## 📋 Alternative Manual Setup

If the environment.yml doesn't work, use manual installation:

### Step 1: Create Environment
```bash
conda create -n palm-oil-grader python=3.9
conda activate palm-oil-grader
```

### Step 2: Install Core Packages
```bash
conda install -c conda-forge flask=2.3.3
conda install -c conda-forge opencv=4.8.1
conda install -c conda-forge numpy=1.24.3
conda install -c conda-forge pillow=10.0.1
conda install -c conda-forge requests=2.31.0
```

### Step 3: Install PyTorch
```bash
conda install pytorch==2.0.1 torchvision==0.15.2 -c pytorch
```

### Step 4: Install pip packages
```bash
pip install Flask-SocketIO==5.3.6
pip install ultralytics==8.0.196
pip install python-socketio==5.8.0
pip install eventlet==0.33.3
pip install roboflow==1.1.9
```

## 🎯 Demo Instructions

### For Client Demo Tomorrow:

1. **Prepare Environment** (5 minutes):
   ```bash
   conda activate palm-oil-grader
   cd C:\Programming\FgvOilPalmFruitGrading
   ```

2. **Start Application** (1 minute):
   ```bash
   python app.py
   ```

3. **Open Browser** (1 minute):
   - Navigate to: `http://localhost:5000`
   - You should see the professional palm oil dashboard

4. **Demo Flow** (10-15 minutes):
   - **Start New Session** → Click "New Session" button
   - **Start Camera** → Click "Start Camera" (uses laptop webcam)
   - **Show Live Detection** → AI will detect objects in real-time
   - **Upload Video** → Demo with video file if camera issues
   - **View Statistics** → Show live counting and percentages
   - **Historical Data** → Browse past detection sessions
   - **Stop Session** → End and save results

## 🛠️ Troubleshooting

### Camera Issues:
- If camera doesn't work, use "Upload Video" feature
- System has mock detection mode for reliable demo

### Port Issues:
- If port 5000 is busy, change in app.py:
  ```python
  socketio.run(app, debug=True, host='0.0.0.0', port=5001)
  ```

### Package Issues:
- Update conda: `conda update conda`
- Clear cache: `conda clean --all`
- Use pip fallback: `pip install -r requirements.txt`

## 📦 Environment Management

### List Environments:
```bash
conda env list
```

### Remove Environment (if needed):
```bash
conda env remove -n palm-oil-grader
```

### Export Environment:
```bash
conda env export > environment_backup.yml
```

## 🎬 Demo Features Ready

✅ **Professional Dashboard** - Exact mockup replica
✅ **Real-time AI Detection** - 6 palm fruit categories
✅ **Live Video Feed** - Camera with bounding boxes
✅ **Task Management** - Start/stop sessions
✅ **Historical Records** - Professional data table
✅ **Statistics Cards** - Live counting and percentages
✅ **Video Upload** - Backup demo option
✅ **WebSocket Updates** - Real-time without refresh
✅ **Sample Data** - Pre-populated for impressive demo
✅ **Error Handling** - Graceful fallbacks

## 🚨 Pre-Demo Checklist

- [ ] Conda environment created and activated
- [ ] All packages installed successfully
- [ ] Application starts without errors
- [ ] Dashboard loads at localhost:5000
- [ ] Camera permission granted (if using webcam)
- [ ] Sample video file ready (backup option)
- [ ] Browser bookmarked to localhost:5000

## 💡 Demo Tips

1. **Start Simple**: Begin with dashboard overview
2. **Show Process**: Demonstrate complete workflow
3. **Highlight AI**: Emphasize real-time detection
4. **Professional Data**: Browse historical records
5. **Interactive**: Let client try the interface
6. **Backup Plan**: Have video upload ready

Your system is production-ready for tomorrow's demo! 🎯