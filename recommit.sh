#!/bin/bash
set -e

cd /Users/heetranpura/seismoforensics

# Completely re-initialize the repository to clear the initial giant commit
rm -rf .git
git init
git remote add origin https://github.com/HeetRanpura/seismoforensics.git
git config user.email "heet@seismoforensics"
git config user.name "Heet Ranpura"

echo "Creating progressive commits..."

# Stage 0: Scaffold
git add .gitignore .python-version .env.example README.md pyproject.toml uv.lock configs/ .github/
git commit -m "chore: initial project scaffold and configurations"

# Stage 1: Utils & Package skeleton
git add src/seismoforensics/__init__.py src/seismoforensics/__main__.py src/seismoforensics/utils/ tests/__init__.py
git commit -m "feat: add utility modules and package skeleton"

# Stage 2: Catalog
git add src/seismoforensics/data/__init__.py src/seismoforensics/data/catalog.py scripts/download_catalog.py tests/test_catalog.py data/catalogs/.gitkeep
git commit -m "feat: implement catalog acquisition from USGS"

# Stage 3: Waveforms
git add src/seismoforensics/data/waveforms.py scripts/download_waveforms.py tests/test_waveforms.py
git commit -m "feat: implement waveform retrieval from EarthScope"

# Stage 4: Preprocessing
git add src/seismoforensics/data/preprocessing.py tests/test_preprocessing.py
git commit -m "feat: add waveform preprocessing and QC"

# Stage 5: Features
git add src/seismoforensics/features/ tests/test_features.py
git commit -m "feat: implement physics-based discriminant features"

# Stage 6: Augmentation
git add src/seismoforensics/data/augmentation.py tests/test_augmentation.py
git commit -m "feat: add synthetic explosion waveform augmentation"

# Stage 7: Splits & Dataset Assembly
git add src/seismoforensics/training/splits.py src/seismoforensics/training/__init__.py scripts/build_dataset.py tests/test_splits.py notebooks/exploratory/.gitkeep
git commit -m "feat: implement dataset assembly and splitting logic"

# Stage 8: Models
git add src/seismoforensics/models/ tests/test_model.py
git commit -m "feat: add multitask 1D CNN model architecture"

# Stage 9: Training
git add src/seismoforensics/training/losses.py src/seismoforensics/training/train.py scripts/train.py
git commit -m "feat: implement training loop and joint loss"

# Stage 10: Evaluation
git add src/seismoforensics/evaluation/ scripts/evaluate.py
git commit -m "feat: add evaluation metrics and performance surface"

# Any remaining files just in case
if [[ $(git status --short | wc -l) -gt 0 ]]; then
    git add -A
    git commit -m "fix: add remaining files"
fi

echo "Force pushing to GitHub..."
git push -u origin main --force

echo "DONE!"
