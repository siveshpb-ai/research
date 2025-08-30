# Data Directory

This directory should contain the following datasets:

## PlantVillage Dataset
Expected structure:
```
data/PlantVillage/
├── class_name_1/
│   ├── image1.jpg
│   └── image2.jpg
├── class_name_2/
└── ...
```

## PlantDoc Dataset (Optional)
Expected structure:
```
data/PlantDoc/
├── images/
│   ├── image1.jpg
│   └── image2.jpg
└── annotations.csv
```

## Download Instructions
1. Download PlantVillage dataset from: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
2. Extract and place in `data/PlantVillage/` directory
3. For PlantDoc, download from: https://github.com/pratikkayal/PlantDoc-Dataset

## Note
The actual image files are not included in this repository due to size constraints.
Please download the datasets separately to run training.
