# Closet Genius 👗
### AI-Powered Personal Wardrobe & Outfit Recommendation System

## 1. Project Overview

Closet Genius is an AI-powered personal wardrobe application that combines Deep Learning, Computer Vision, Color Analysis, and Recommendation Algorithms to help users organize their clothing items and generate suitable outfit combinations.

The application allows users to upload individual clothing item images into their wardrobe. Each uploaded image is processed by a trained deep learning model to predict its clothing category. The system also analyzes the item's dominant color and stores its information in the wardrobe database.

After adding clothing items, the user selects one item from the wardrobe and chooses an occasion. The recommendation system analyzes the selected item and searches the available wardrobe items to generate up to three suitable outfit recommendations.

## 2. Project Workflow

The system follows these main steps:

1. **Image Upload:** The user uploads an individual clothing item image.
2. **Image Classification:** MobileNetV2 predicts the clothing category.
3. **Color Analysis:** The dominant color is extracted from the uploaded image.
4. **Wardrobe Storage:** The image and its metadata are stored in the wardrobe.
5. **Item Selection:** The user selects one item from the available wardrobe.
6. **Occasion Selection:** The user chooses the occasion for the outfit.
7. **Outfit Recommendation:** The recommendation algorithm evaluates compatible items and generates up to three ranked outfit suggestions.

## 3. Clothing Categories

The classification model recognizes five clothing categories:

| Category | Description |
|---|---|
| Topwear | Shirts, T-shirts, hoodies, and similar items |
| Bottomwear | Trousers, jeans, skirts, and similar items |
| Dress | Dresses |
| Shoes | Different types of footwear |
| Bags | Handbags and other bags |

## 4. Dataset Collection and Preparation

The main dataset used for model development was the Lamoda Fashion Product Images Dataset.

**Dataset source:** [Lamoda Fashion Product Images – Hugging Face](https://huggingface.co/datasets/PestoRosso/lamoda-fashion-product-images)

The original dataset contains 44,239 fashion product records. A selected subset of 30,664 images belonging to the five target clothing categories was used.

### Data Exploration

The dataset exploration stage included:

- Inspecting image samples from different clothing categories.
- Analyzing the distribution of images across classes.
- Checking image dimensions and formats.
- Identifying missing or corrupted images.
- Understanding class imbalance before model training.

### Image Preprocessing

The following preprocessing operations were applied:

- Converting images to RGB format.
- Resizing images to 224 × 224 pixels.
- Preserving the original aspect ratio.
- Applying padding to obtain consistent image dimensions.
- Saving processed images in JPEG format.

### Dataset Splitting

The dataset was divided using a stratified split to preserve class distribution.

| Dataset Split | Number of Images | Percentage |
|---|---:|---:|
| Training | 21,464 | 70% |
| Validation | 4,600 | 15% |
| Testing | 4,600 | 15% |
| **Total** | **30,664** | **100%** |

## 5. Deep Learning Models

Two deep learning approaches were implemented and evaluated for clothing classification.

### 5.1 Custom Convolutional Neural Network (CNN)

A custom CNN architecture was developed as a baseline classification model.

The model uses convolutional layers to extract visual features from clothing images, followed by pooling and classification layers to predict the corresponding clothing category.

The training process included:

- Preparing image batches for training.
- Training the CNN on the training dataset.
- Monitoring training and validation accuracy.
- Monitoring training and validation loss.
- Evaluating the trained model on the test dataset.

**Test Accuracy: 96.57%**

### 5.2 MobileNetV2 – Transfer Learning

MobileNetV2 was implemented using Transfer Learning.

A pretrained MobileNetV2 architecture was used as the feature extraction backbone, with a classification component adapted to the five clothing categories.

The model was trained and evaluated using the same dataset split to make the comparison fair.

**Test Accuracy: 98.37%**

### 5.3 Model Comparison

Both models were evaluated using classification metrics, including accuracy, precision, recall, and F1-score.

| Evaluation Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Test Accuracy | 96.57% | 98.37% |
| Macro F1-score | 0.8940 | 0.9223 |
| Weighted F1-score | 0.9683 | 0.9857 |

MobileNetV2 achieved better overall performance and was selected as the final classification model.

### 5.4 Final Model Export

The selected MobileNetV2 model was exported in Keras `.keras` format.

The trained model was uploaded to Hugging Face so the Streamlit application could download and load it when needed.

**Model Repository:** [Closet Genius – Hugging Face](https://huggingface.co/Elaria-Shenoda18/closet-genius-model)

## 6. Computer Vision and Color Analysis

In addition to clothing classification, Closet Genius analyzes the dominant color of each uploaded clothing item.

### 6.1 Dominant Color Extraction

K-Means clustering is used to group image pixels into color clusters.

The dominant cluster is selected to represent the main color of the clothing item.

The extracted color is represented using:

- RGB values.
- HEX color codes.
- Descriptive color names.

### 6.2 Color Compatibility

To compare clothing colors, the system uses color analysis techniques.

The process includes:

1. Representing colors using RGB values.
2. Converting colors into the CIELAB color space.
3. Calculating color differences using Delta E CIE2000.
4. Using color compatibility scores during outfit ranking.

This allows the recommendation system to evaluate how well different clothing colors work together.

## 7. Outfit Recommendation System

The outfit recommendation component is a rule-based algorithm, separate from the deep learning classification model.

Its purpose is to generate suitable outfit combinations using the items already available in the wardrobe.

### 7.1 Category Compatibility

The system determines which clothing categories can be combined with the selected item.

Examples:

| Selected Category | Compatible Categories |
|---|---|
| Topwear | Bottomwear, Shoes, Bags |
| Bottomwear | Topwear, Shoes, Bags |
| Dress | Shoes, Bags |
| Shoes | Topwear, Bottomwear, Bags |
| Bags | Topwear, Bottomwear, Shoes |

### 7.2 Occasion Suitability

The user selects one of the supported occasions:

- Casual
- Work
- Formal
- Party
- Sport

The recommendation algorithm considers occasion suitability when evaluating outfit combinations.

### 7.3 Recommendation Scoring

Each candidate outfit is evaluated using multiple factors:

- Color compatibility score.
- Occasion suitability score.
- Category compatibility.
- Recommendation diversity.

The system calculates a final score to rank the candidate combinations.

### 7.4 Final Recommendations

The system ranks valid combinations and returns up to three recommendations.

Each recommendation displays the selected clothing items and their corresponding color information and recommendation score.

The number of returned recommendations depends on the valid combinations available in the user's wardrobe.

## 8. Wardrobe Database

SQLite is used to store wardrobe item information.

Each registered clothing item contains information such as:

- Item ID.
- Image path.
- Predicted clothing category.
- Dominant color name.
- HEX color value.

The database functionality supports adding, retrieving, updating, and deleting wardrobe items.

Uploaded clothing images are stored in the application's wardrobe images directory.

## 9. Streamlit Application

The application was developed using Streamlit to provide an interactive interface.

The main application workflow includes:

### 9.1 Add Clothing Items

- Upload an individual clothing image.
- Process the image using the classification model.
- Extract its dominant color.
- Save the image and item information in the wardrobe.

### 9.2 Select an Item and Occasion

- Browse the available wardrobe items.
- Select one item as the starting point for an outfit.
- Choose the occasion.

### 9.3 View Outfit Recommendations

- Generate compatible outfit combinations.
- Rank recommendations using the final scoring system.
- Display up to three recommendations.

## 10. Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | Deep learning model development |
| MobileNetV2 | Transfer Learning for image classification |
| OpenCV / Pillow | Image processing |
| NumPy | Numerical operations |
| Pandas | Dataset analysis |
| Scikit-learn | Evaluation metrics and machine learning utilities |
| Matplotlib / Seaborn | Data visualization |
| Colour Science | Color space conversion and color difference analysis |
| SQLite | Wardrobe database |
| Streamlit | Interactive web application |
| Hugging Face Hub | Trained model hosting |

## 11. Project Structure

```text
Closet-Genius/
│
├── 01_Dataset/
│   ├── Original/
│   ├── Processed/
│   └── Splits/
│
├── 02_Checkpoints/
│   ├── CNN/
│   └── MobileNetV2/
│
├── notebooks/
│   └── Closet_Genius_Main-2.ipynb
│
├── 05_Application/
│   ├── model/
│   ├── database/
│   └── wardrobe_images/
│
├── app/
│   ├── app.py
│   ├── wardrobe.py
│   ├── model/
│   └── database/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 12. Installation and Local Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/elaria2023-pixel/Closet-Genius.git
cd Closet-Genius
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Run the Application

```bash
streamlit run app/app.py
```

The application downloads the trained model from the public Hugging Face repository when required.

## 13. Live Application

The application is deployed using Streamlit Community Cloud.

**Live Demo:** [Closet Genius – Streamlit](https://closet-genius-elaria.streamlit.app/)

**GitHub Repository:** [Closet Genius](https://github.com/elaria2023-pixel/Closet-Genius)

**Hugging Face Model:** [Closet Genius Model](https://huggingface.co/Elaria-Shenoda18/closet-genius-model)

## 14. Important Notes

- The classification model recognizes five clothing categories.
- The recommendation system uses rule-based logic and color analysis; it is not a separately trained deep learning model.
- Recommendations are generated using the items available in the wardrobe.
- The deployed demonstration uses a shared wardrobe.
- Streamlit Community Cloud local storage is not guaranteed to persist across application restarts.

## 15. Team Contributions

The project was developed collaboratively by two team members.

### Team Member 1
Responsible for the machine learning and deep learning development.

### Team Member 2
Responsible for application development and system integration.

Both members collaborated on project planning, testing, debugging, and final project preparation.

## 16. Project Goal

The main goal of Closet Genius is to demonstrate how Deep Learning, Computer Vision, Color Analysis, and Recommendation Algorithms can be integrated into a practical application that helps users organize their personal wardrobes and discover suitable outfit combinations.
