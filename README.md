# 🌿 Plant Disease Detection using MobileNetV2

An end-to-end deep-learning project for classifying plant leaf images into **23 plant-health and disease categories**. The project covers dataset validation, exploratory data analysis (EDA), image preprocessing, transfer learning with MobileNetV2, model evaluation, and deployment as a public web application.

## 🚀 Live application

**Try the application:**  
https://chukskalu-plant-disease-detection.static.hf.space/index.html

The web application accepts a plant-leaf image and returns:
- The predicted class.
- The model's confidence score for that prediction.
- The three highest-scoring class predictions.

> **Important:** The output is an AI model prediction, not a laboratory diagnosis or a substitute for advice from a qualified agricultural professional.

---

## Project overview

This project was developed as a complete image-classification workflow, from preparing the image dataset to making predictions through a browser-based interface.

| Component | Description |
|---|---|
| Task | Multiclass plant-leaf image classification |
| Model | MobileNetV2 with transfer learning |
| Number of classes | 23 |
| Input image size | 224 × 224 pixels |
| Input channels | 3 (RGB) |
| Output | 23 class probabilities |
| Training framework | TensorFlow / Keras |
| API | FastAPI |
| Frontend | HTML, CSS and JavaScript |
| Backend hosting | Render |
| Frontend hosting | Hugging Face Spaces |

## Supported plant categories

The model recognises the following 23 categories:

1. Apple — Apple scab
2. Apple — Black rot
3. Apple — Cedar apple rust
4. Apple — Healthy
5. Corn (maize) — Cercospora leaf spot / Gray leaf spot
6. Corn (maize) — Common rust
7. Corn (maize) — Northern leaf blight
8. Corn (maize) — Healthy
9. Pepper (bell) — Bacterial spot
10. Pepper (bell) — Healthy
11. Potato — Early blight
12. Potato — Late blight
13. Potato — Healthy
14. Tomato — Bacterial spot
15. Tomato — Early blight
16. Tomato — Late blight
17. Tomato — Leaf mold
18. Tomato — Septoria leaf spot
19. Tomato — Spider mites (two-spotted spider mite)
20. Tomato — Target spot
21. Tomato — Tomato yellow leaf curl virus
22. Tomato — Tomato mosaic virus
23. Tomato — Healthy

The class-index ordering is maintained in `class_names.json` and must remain consistent with the model's output layer.

---

## Dataset and preparation

The notebook records the following dataset preparation results:

| Dataset preparation item | Result |
|---|---:|
| Images initially indexed | 35,725 |
| Unique images retained | 35,703 |
| Duplicate images removed | 22 |
| Empty files detected | 0 |
| Corrupt/unreadable images detected | 0 |
| Number of classes | 23 |
| Crops represented | 5 |

The dataset covers apple, corn (maize), pepper, potato and tomato leaf images.

### Data split

The unique image records were divided using stratified sampling with a fixed random seed (`42`).

| Subset | Images | Proportion |
|---|---:|---:|
| Training | 24,992 | 70% |
| Validation | 5,355 | 15% |
| Testing | 5,356 | 15% |
| **Total** | **35,703** | **100%** |

Stratification was applied using the class labels to preserve class representation across the subsets.

### Data validation and preprocessing

The notebook implements the following steps:

1. Identify image files with JPG, JPEG, PNG and BMP extensions.
2. Check for empty files and unreadable/corrupt images.
3. Calculate image hashes and remove duplicate image records.
4. Encode the 23 class labels into integer indices.
5. Create stratified training, validation and test splits.
6. Resize images to 224 × 224 pixels.
7. Apply MobileNetV2-specific input preprocessing for model training and evaluation.

Class weights were calculated from the training labels to account for differences in class frequencies.

## Exploratory data analysis

The notebook includes visual and statistical EDA, including:

- Image counts for each of the 23 classes.
- Aggregated image counts across the five crop groups.
- Comparison of healthy and diseased image categories.
- Sample image grids showing examples from the classes.
- Inspection of class imbalance.
- Visualisation of original and augmented leaf images.

### Feature-space exploration

For additional exploratory analysis, MobileNetV2 ImageNet features were extracted from a sample of 100 images per class (2,300 images in total).

The notebook then applied:
- Global average pooled MobileNetV2 feature extraction (1,280 features per image).
- Principal Component Analysis (PCA), retaining 50 components.
- t-distributed Stochastic Neighbour Embedding (t-SNE) for two-dimensional visualisation.
- K-Means clustering with seven clusters.
- Silhouette score, Adjusted Rand Index (ARI), Normalised Mutual Information (NMI) and cluster purity.

The 50 PCA components retained **66.09%** of the variance in the extracted feature matrix. These feature-space and clustering analyses are exploratory; they are not substitutes for the supervised classification evaluation.

---

## Model development

### MobileNetV2 transfer learning

The selected model uses MobileNetV2 as its pretrained feature-extraction backbone. The notebook builds the network with ImageNet weights and initially freezes the backbone while training a new classification head for the 23 target classes.

The classification head includes:
- Global average pooled MobileNetV2 features.
- Dropout with a rate of 0.30.
- A Dense output layer with 23 units and softmax activation.

### Training configuration

| Setting | Configuration |
|---|---|
| Backbone | MobileNetV2 |
| Initial backbone weights | ImageNet |
| Input dimensions | 224 × 224 × 3 |
| Output units | 23 |
| Output activation | Softmax |
| Optimiser | Adam |
| Initial learning rate | 0.001 |
| Loss function | Sparse categorical cross-entropy |
| Batch size | 32 |
| Maximum epochs | 15 |
| Class weighting | Balanced class weights |
| Data augmentation | Random flip, rotation, zoom and contrast |
| Model checkpoint | Best validation-loss checkpoint |
| Learning-rate control | ReduceLROnPlateau |
| Early stopping | EarlyStopping on validation loss |

The best checkpoint is saved based on validation loss. The notebook also includes learning-rate reduction and early stopping to help manage training.

### Image preprocessing at inference

The deployed API uses the MobileNetV2 preprocessing convention:

`tf.keras.applications.mobilenet_v2.preprocess_input`

Uploaded images are converted to RGB and resized to 224 × 224 before prediction. The preprocessing method and class ordering must match those used when the model was trained.

---

## Model evaluation

The notebook evaluates the trained model on the held-out test split of **5,356 images**. It calculates accuracy, macro-averaged precision/recall/F1, weighted precision/recall/F1, and a class-level classification report.

### Overall test-set results

| Metric | Score |
|---|---:|
| Accuracy | 0.6576 |
| Macro precision | 0.7326 |
| Macro recall | 0.6026 |
| Macro F1-score | 0.5748 |
| Weighted precision | 0.7410 |
| Weighted recall | 0.6576 |
| Weighted F1-score | 0.6215 |

The notebook also produces a class-level precision, recall and F1-score report and a visual comparison of these metrics across the 23 classes.

**Interpretation:** The difference between macro-averaged and weighted metrics is relevant because the dataset has unequal class frequencies. The results should therefore be considered at both aggregate and per-class levels. The reported test results describe this held-out dataset and should not be interpreted as a guarantee of performance on every field image or capture condition.

---

## Deployment architecture

The public application separates the browser interface from the model-serving API.

```text
                 User
                  |
                  v
       Hugging Face Static Space
          HTML / CSS / JavaScript
                  |
          Image upload (HTTP)
                  |
                  v
          Render Web Service
             FastAPI API
                  |
          Image validation
          RGB conversion
          Resize to 224 × 224
          MobileNetV2 preprocessing
                  |
                  v
           MobileNetV2 model
             23 output scores
                  |
                  v
       Predicted class + confidence
          + top-three predictions
                  |
                  v
          Browser result display
```

### Frontend — Hugging Face Spaces

The static frontend provides:
- Image upload for JPG, JPEG, PNG and BMP files.
- A preview of the selected image.
- A button to request a prediction.
- A prediction result section.
- A top-three prediction display.

**Frontend:**  
https://chukskalu-plant-disease-detection.static.hf.space/index.html

### Backend — Render

The FastAPI backend:
- Loads the saved MobileNetV2 model and class names.
- Accepts uploaded images through the prediction endpoint.
- Validates and preprocesses the image.
- Runs model inference.
- Returns the predicted class, confidence and top-three results as JSON.

**API base URL:**  
https://a-multi-class-deep-learning-disease.onrender.com

**API health endpoint:**  
https://a-multi-class-deep-learning-disease.onrender.com/health

**Interactive API documentation:**  
https://a-multi-class-deep-learning-disease.onrender.com/docs

### API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Check API and model readiness |
| POST | `/predict` | Submit a leaf image for classification |

The prediction endpoint accepts an image upload and returns a JSON response containing the filename, predicted class, confidence and top-three predictions.

### Example prediction response

The following is an example from a successful application test:

```json
{
  "filename": "leaf-spot.jpg",
  "predicted_class": "Tomato_Septoria_leaf_spot",
  "confidence": 0.7750168442726135,
  "top_predictions": [
    {
      "class": "Tomato_Septoria_leaf_spot",
      "confidence": 0.7750168442726135
    },
    {
      "class": "Apple___Cedar_apple_rust",
      "confidence": 0.1597428172826767
    },
    {
      "class": "Apple___Black_rot",
      "confidence": 0.05570938065648079
    }
  ]
}
```

The confidence value is the model's score for that individual prediction. It is not the model's overall test accuracy.

---

## Repository contents

The deployed backend requires the following core files:

```text
.
├── main.py
├── mobilenetv2_model.pkl
├── class_names.json
├── requirements.txt
└── README.md
```


## Limitations and responsible use

- The model predicts among the 23 categories represented in its training data; it is not a universal plant-disease detector.
- Image quality, lighting, background, leaf orientation and disease presentation may affect predictions.
- A high confidence score does not establish a confirmed diagnosis.
- The test-set results show that performance varies by class; users should review class-level metrics rather than relying on accuracy alone.
- The public demo is intended for educational and research demonstration, not as the sole basis for agricultural treatment decisions.
- The free hosting services may experience cold starts or temporary delays after periods of inactivity.

## Future improvements

Potential next steps include:
- Broader external validation using independently collected field images.
- Further investigation of classes with lower recall or F1-scores.
- Confidence calibration and uncertainty analysis.
- Model explainability visualisations, such as Grad-CAM.
- Monitoring prediction behaviour across different image conditions.
- More extensive testing of the deployed API and frontend.

---

## Author

**ChuksKalu**

GitHub: https://github.com/ProfChukwuemeka10

---

## Acknowledgement

This project brings together image-data preparation, exploratory analysis, transfer learning, model evaluation and web deployment to demonstrate an end-to-end deep-learning application for plant-leaf classification.
