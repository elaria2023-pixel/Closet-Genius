# Closet Genius 👗

### AI-Powered Personal Wardrobe & Outfit Recommendation System

Closet Genius is an AI-powered application that helps users organize their personal clothing items and receive outfit recommendations based on a selected clothing item and occasion.

## Project Overview

The application allows users to:

1. Upload individual clothing item images.
2. Automatically classify each item into one of five categories.
3. Extract the dominant color of each clothing item.
4. Store clothing items in a personal wardrobe.
5. Select one wardrobe item and an occasion.
6. Receive exactly three outfit recommendations.

## Clothing Categories

- Topwear
- Bottomwear
- Dress
- Shoes
- Bags

## Machine Learning Model

Two deep learning models were developed and evaluated:

- Custom Convolutional Neural Network (CNN)
- MobileNetV2 with Transfer Learning

MobileNetV2 achieved the best test performance and was selected for the application.

| Metric | MobileNetV2 |
|---|---:|
| Test Accuracy | 98.37% |
| Macro F1-score | 0.9223 |
| Weighted F1-score | 0.9857 |
| Total Parameters | 2,422,597 |

The trained model is hosted on Hugging Face.

**Model Repository:**  
https://huggingface.co/Elaria-Shenoda18/closet-genius-model

## Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2
- Streamlit
- SQLite
- NumPy
- Pillow
- Colour Science
- Scikit-learn
- Hugging Face Hub

## Project Structure

```text
Closet-Genius/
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

## Run Locally

1. Clone this repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Closet-Genius
```

2. Install the dependencies:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit application:

```bash
streamlit run app/app.py
```

The application downloads the trained model from the public Hugging Face repository on first startup.

## Model Input

- Image size: 224 × 224
- Color channels: RGB
- Number of output classes: 5

## Notes

- The application uses SQLite for wardrobe metadata storage.
- Clothing images are stored in the application's local wardrobe images directory.
- The deployed demonstration uses a shared wardrobe.
- Streamlit Community Cloud local storage is not guaranteed to persist across restarts.

## Project Goal

To demonstrate how deep learning, image classification, color analysis, and recommendation logic can be integrated into a practical AI-powered application.
