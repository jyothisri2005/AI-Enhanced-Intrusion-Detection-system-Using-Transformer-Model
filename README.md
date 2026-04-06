# AI-Enhanced Intrusion Detection System Using Transformer Model

An advanced intrusion detection system leveraging transformer neural networks to detect network anomalies and cyber threats with high accuracy.

## 📋 Project Overview

This project implements a state-of-the-art Intrusion Detection System (IDS) using Transformer-based deep learning models. It combines the power of modern NLP-inspired architecture with cybersecurity applications to identify network intrusions and anomalies in real-time.

## 🎯 Features

- **Transformer-based Architecture**: Utilizes self-attention mechanisms for detecting complex patterns in network traffic
- **Multi-class Classification**: Identifies multiple types of attacks and normal traffic
- **Explainable AI**: SHAP integration for model interpretability and feature importance analysis
- **REST API**: FastAPI-based endpoint for real-time predictions
- **High Performance**: Optimized for both accuracy and inference speed
- **Data Processing Pipeline**: Automated preprocessing and feature engineering

## 📁 Project Structure

```
ids-project/
├── api/                          # FastAPI application
│   └── app.py                   # REST API endpoints
├── data/                         # Dataset files
│   ├── kdd_test.csv
│   ├── kdd_train.csv
│   └── processed/               # Preprocessed data
│       ├── X_train.npy
│       ├── X_test.npy
│       ├── y_train.npy
│       ├── y_test.npy
│       └── encoder.pkl          # Feature encoder
├── model/                        # Model files
│   ├── transformer_model.py     # Model architecture
│   ├── train.py                 # Training script
│   ├── predict.py               # Prediction script
│   └── ids_transformer.pt       # Trained model weights
├── preprocessing/               # Data preprocessing
│   ├── preprocess.py
│   ├── preprocess_kdd.py
│   ├── encoder.pkl
│   └── scaler.pkl
├── evaluation/                  # Evaluation metrics
│   ├── metrics.py
│   └── confusion_matrix.py
├── explainability/              # Model explainability
│   ├── shap_explainer.py
│   └── __init__.py
├── utils/                       # Utility functions
│   └── helpers.py
└── saved_models/                # Saved model checkpoints
    └── transformer_ids.pth
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip or conda
- Git

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/jyothisri2005/AI-Enhanced-Intrusion-Detection-system-Using-Transformer-Model.git
cd AI-Enhanced-Intrusion-Detection-system-Using-Transformer-Model
```

2. **Create a virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Data Preparation

1. Place your datasets in the `data/` directory
2. Run the preprocessing script:
```bash
python preprocessing/preprocess_kdd.py
```

### Training

Train the transformer model:
```bash
python model/train.py
```

### Making Predictions

Use the prediction script:
```bash
python model/predict.py --input path/to/data.csv
```

## 🔍 Model Explainability

Use SHAP for understanding model decisions:
```python
from explainability.shap_explainer import SHAPExplainer

explainer = SHAPExplainer(model)
shap_values = explainer.explain_predictions(X_test)
```

## 📊 API Usage

Start the FastAPI server:
```bash
uvicorn api.app:app --reload
```

Make predictions via REST API:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"data": [...]}'
```

## 📈 Performance Metrics

The model is evaluated using:
- **Accuracy**: Overall classification accuracy
- **Precision & Recall**: Per-class metrics
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed classification analysis
- **ROC-AUC**: Receiver operating characteristic curve

Run evaluation:
```bash
python evaluation/metrics.py
```

## 🔧 Technologies Used

- **PyTorch**: Deep learning framework
- **Transformers**: Attention mechanisms
- **FastAPI**: API framework
- **SHAP**: Model interpretability
- **scikit-learn**: Machine learning utilities
- **Pandas & NumPy**: Data processing
- **Matplotlib & Seaborn**: Visualization

## 📝 Dataset

The project uses the KDD Cup 1999 dataset or similar network intrusion datasets. Data files are excluded from version control (see `.gitignore`).

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💻 Author

**Jyothi Sri** - jyothisri2005

## 🙏 Acknowledgments

- KDD Cup 1999 Dataset
- PyTorch team
- Transformer research community
- SHAP library contributors

## 📞 Contact

For questions or suggestions, please reach out:
- GitHub: [@jyothisri2005](https://github.com/jyothisri2005)
- Email: jyothisri2005@example.com

## ⚠️ Important Notes

- Large data files and model weights should be downloaded separately or generated through training
- Ensure proper data preprocessing before model training
- API should be secured with authentication for production deployment
- Regular model retraining is recommended with new threat data

---

**Last Updated**: April 2026
