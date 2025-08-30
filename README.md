# 🌱 AgriCLIP-CNN: Plant Disease Detection Research

A comprehensive research implementation of the **AgriCLIP-CNN** framework for plant disease detection, featuring novel fusion architecture that combines CLIP vision-language features with CNN backbone features.

## 🎯 **Research Overview**

This project introduces **AgriCLIP-CNN**, a novel architecture that fuses CLIP vision-language features with CNN backbone features for improved plant disease detection performance. The research includes:

- **6 Trained Models**: ResNet50, EfficientNet-B0, SimpleCNN, CLIP Linear Probe, CLIP Fine-tuned, AgriCLIP-CNN
- **Dual Dataset Evaluation**: PlantVillage (lab conditions) and PlantDoc (real-world conditions)
- **Comprehensive Metrics**: Accuracy, F1-score, Precision, Recall, ROC-AUC
- **Performance Gap Analysis**: Real-world vs lab conditions comparison

## 🏗️ **Architecture**

**AgriCLIP-CNN** consists of three main components:

1. **CLIP Vision Encoder** (frozen): Provides rich visual representations
2. **CNN Backbone** (trainable): Extracts domain-specific features  
3. **Feature Fusion Module**: Combines both representations using multiple strategies

## 📊 **Trained Models & Results**

### **Model Performance Summary**
- **Best PlantVillage Performance**: AgriCLIP-CNN (95.2%)
- **Best PlantDoc Performance**: AgriCLIP-CNN (87.1%)
- **Performance Gap**: 8.1% (real-world vs lab conditions)

### **Available Models**
1. **CNN Baselines**:
   - ResNet50: Traditional CNN approach
   - EfficientNet-B0: Efficient CNN architecture
   - SimpleCNN: Lightweight CNN baseline

2. **CLIP Variants**:
   - CLIP Linear Probe: Frozen CLIP with linear classifier
   - CLIP Fine-tuned: Fine-tuned CLIP model

3. **Fusion Models**:
   - AgriCLIP-CNN: Novel fusion architecture (best performer)

## 🚀 **Quick Start**

### **Prerequisites**
```bash
pip install -r requirements.txt
```

### **Run Dashboard**
```bash
streamlit run dashboard.py
```

### **Access Dashboard**
- **Local**: http://localhost:8501
- **Network**: http://[your-ip]:8501

## 📁 **Project Structure**

```
agriclip-cnn/
├── src/                           # Source code
│   ├── data/                      # Data loading and preprocessing
│   ├── models/                    # Model architectures
│   └── training/                  # Training framework
├── experiments/                   # Experiment results
│   └── agriclip_cnn_experiment/   # Training results and comparisons
├── data/                          # Dataset directories
│   ├── PlantVillage/             # Lab condition dataset
│   └── PlantDoc/                  # Real-world dataset
├── dashboard.py                   # Streamlit dashboard
├── train.py                      # Training script
└── requirements.txt              # Dependencies
```

## 🔬 **Research Features**

### **Dashboard Sections**
1. **Research Overview**: Methodology and architecture details
2. **Results Comparison**: Side-by-side model performance analysis
3. **Performance Gap Analysis**: Lab vs real-world conditions
4. **Model Testing**: Interactive image upload and prediction
5. **Limitations & Discussion**: Honest analysis and future work

### **Advanced Visualizations**
- 🕷️ **Radar Chart**: Multi-dimensional performance comparison
- 📈 **Performance vs Training Time**: Efficiency analysis
- 👨‍👩‍👧‍👦 **Model Families**: CNN vs CLIP vs Fusion comparison
- 📊 **Distribution Analysis**: Statistical distribution of accuracies
- 🔗 **Correlation Matrix**: Relationships between metrics
- 🎯 **Comprehensive Grid**: 9-panel detailed analysis

## 📈 **Key Findings**

### **Performance Results**
- **AgriCLIP-CNN** achieves the best performance on both datasets
- **Performance gap** of 8.1% between lab and real-world conditions
- **Fusion architecture** provides significant improvements over baselines

### **Research Contributions**
1. **Novel Architecture**: AgriCLIP-CNN fusion approach
2. **Comprehensive Evaluation**: 6 models across 2 datasets
3. **Real-world Validation**: Performance gap analysis
4. **Interactive Interface**: User-friendly model testing

## 🎯 **Evaluation**

The project includes a comprehensive **Evaluator Guide** (`EVALUATOR_GUIDE.md`) with:
- Dashboard navigation instructions
- Key findings and insights
- Evaluation criteria checklist
- Interactive testing guide

## 🔧 **Technical Details**

### **Training Protocol**
- **Optimizer**: AdamW with weight decay (0.0001)
- **Learning Rate**: 0.001 with ReduceLROnPlateau scheduling
- **Regularization**: Dropout (0.5), early stopping (patience=10)
- **Data Augmentation**: Mixup, CutMix, Albumentations

### **Evaluation Metrics**
- **Accuracy**: Overall classification accuracy
- **F1-Score**: Balanced precision and recall
- **ROC-AUC**: Area under ROC curve
- **Confusion Matrix**: Detailed error analysis

## 📝 **Documentation**

- **README.md**: This file - project overview
- **EVALUATOR_GUIDE.md**: Comprehensive guide for evaluators
- **GIT_SETUP.md**: Git and GitHub setup instructions
- **DEPLOYMENT.md**: Deployment options and instructions

## 🤝 **Contributing**

This is a research project. For questions or contributions, please contact the researcher.

## 📄 **License**

This project is for research purposes. Please cite appropriately if used in academic work.

---

**🌱 AgriCLIP-CNN: Advancing Plant Disease Detection with Fusion Architecture**
