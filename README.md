# ♻️ Waste Classifier — Zero-Shot, Few-Shot and Unsupervised Learning with CLIP

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![CLIP](https://img.shields.io/badge/OpenAI-CLIP%20ViT--B%2F32-412991)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM%20%7C%20KMeans-F7931E?logo=scikitlearn&logoColor=white)
![Gradio](https://img.shields.io/badge/UI-Gradio%204-FF7C00)

A **Gradio web app** that sorts photos of waste into **cardboard, glass, metal, paper and plastic** using **CLIP ViT-B/32** image embeddings, and compares three ways of learning from them:

| Approach | Labels needed | How it works |
|---|---|---|
| **Zero-shot** | none | Image embedding vs. an ensemble of text prompts per class (prompt weights calibrated on data) |
| **Few-shot** | a few per class | Linear SVM trained on CLIP embeddings, 5-fold cross-validation |
| **Unsupervised** | none | K-Means (k = 5) clustering of embeddings, compared against the true classes |

> 📄 Code for the paper **"Multimodal Learning with CLIP for Flexible Waste Classification"** (IEEE IC3SIS 2026): [IEEE Xplore](https://ieeexplore.ieee.org/document/11608299)

An optional **occlusion heatmap** shows which regions of the image drove the zero-shot prediction.

<p align="center">
  <img src="outputs/embedding_visualization.png" width="48%" alt="2-D projection of CLIP embeddings coloured by class">
  <img src="outputs/cluster_vs_class.png" width="48%" alt="K-Means clusters versus true classes">
</p>

---

## ✨ Features

- Zero-shot classification with **prompt ensembles** (5 prompts per class) and optional prompt-weight calibration
- Few-shot **SVM** on CLIP features with cross-validation
- **K-Means** clustering with cluster-vs-class cross-tab and t-SNE / PCA plots
- **Explainability**: occlusion-sensitivity heatmap over a 12×12 grid
- Top-3 predictions, confusion matrices and macro precision / recall / F1
- Clean Gradio interface, runs on CPU or GPU

## 📊 Results

<p align="center">
  <img src="outputs/zero_shot_confusion_matrix.png" width="45%" alt="Zero-shot confusion matrix">
  <img src="outputs/few_shot_confusion_matrix.png" width="45%" alt="Few-shot confusion matrix">
</p>

## 🛠️ Tech stack

Python · PyTorch · OpenAI CLIP · scikit-learn · NumPy / pandas · Matplotlib / Seaborn · Gradio

## 🚀 Getting started

```bash
git clone https://github.com/K-Jyothish/Waste-Classifier.git
cd Waste-Classifier
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Run the web app
```bash
python app/app.py
# open http://127.0.0.1:7860
```
Pretrained artifacts (`models/few_shot_svm.pkl`, `models/kmeans.pkl`, `outputs/clip_embeddings.npz`) are included, so the app runs without retraining.

### Retrain from your own images
Put images in one folder per class (`dataset/cardboard/`, `dataset/glass/`, …), then:
```python
from utils.data_utils import extract_clip_embeddings
extract_clip_embeddings("dataset", "outputs/clip_embeddings.npz")
```
```bash
python main.py      # trains the few-shot SVM and evaluates the calibrated zero-shot model
```

## 🗂️ Project structure

```
Waste-Classifier/
├── app/app.py                # Gradio app: zero-shot, few-shot, clustering, heatmap
├── main.py                   # training / evaluation entry point
├── utils/
│   ├── data_utils.py         # CLIP loading + embedding extraction
│   ├── zero_shot.py          # prompt ensembles, calibration, metrics
│   ├── model_utils.py        # few-shot SVM training
│   └── clustering_utils.py   # K-Means + visualisation
├── models/                   # few_shot_svm.pkl, kmeans.pkl, zero_shot_config.json
├── outputs/                  # embeddings, confusion matrices, plots
└── requirements.txt
```

## 📦 Dataset

Images of five recyclable material classes: cardboard, glass, metal, paper and plastic. Put them in one folder per class, as described above.

## 🔮 Future work

- Add an "organic / general trash" class
- Fine-tune CLIP with a linear probe or LoRA
- Deploy on Hugging Face Spaces

## 📄 Publication

If you use this work, please cite:

> Jyothish K, "Multimodal Learning with CLIP for Flexible Waste Classification," *IEEE IC3SIS 2026*. [IEEE Xplore](https://ieeexplore.ieee.org/document/11608299)

## 👤 Author

**Jyothish K** · [Website](https://www.jyothishk.online/) · [LinkedIn](https://www.linkedin.com/in/jyothish-k-3bb287241)

## 📜 License

MIT License – see [LICENSE](LICENSE).
