#!/usr/bin/env bash
# Usage:  bash upload.sh https://github.com/<username>/customer-churn-prediction.git
# Run from the project folder (Git Bash on Windows, Terminal on Mac/Linux).
set -e
REPO_URL="$1"
if [ -z "$REPO_URL" ]; then
  echo "Usage: bash upload.sh <github-repo-url>"; exit 1
fi
command -v git >/dev/null || { echo "git is not installed"; exit 1; }
[ -d .git ] || git init -q
git branch -M main

commit() {  # commit "<message>" <paths...>
  msg="$1"; shift
  git add "$@"
  if git diff --cached --quiet; then echo "skip (nothing new): $msg"; else git commit -q -m "$msg" && echo "done: $msg"; fi
}

commit "Add project setup: gitignore, license and requirements" .gitignore LICENSE requirements.txt
commit "Add churn prediction pipeline: EDA, model comparison, tuning, evaluation" churn_prediction.py
commit "Add step-by-step Jupyter notebook" churn_prediction.ipynb
commit "Add EDA, evaluation and feature importance charts" images model_comparison.csv
commit "Add trained model" churn_model.joblib
commit "Add Streamlit app for single and batch prediction" app.py

echo
echo "The docs/ folder (report + presentation) has placeholder names like [Student Name]."
read -r -p "Upload docs/ too? Only say y after you edited your name in them (y/N): " ans
if [ "$ans" = "y" ] || [ "$ans" = "Y" ]; then
  commit "Add project report and presentation" docs
else
  echo "docs/ skipped"
fi

commit "Add README with results and run instructions" README.md

git remote remove origin 2>/dev/null || true
git remote add origin "$REPO_URL"
git push -u origin main
echo "Uploaded: $REPO_URL"
