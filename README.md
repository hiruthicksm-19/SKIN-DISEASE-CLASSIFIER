# Skin Disease Classification Flask App

A web application for classifying skin diseases using a trained Swin Transformer model.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the application:
```bash
python app.py
```

3. Open your browser and go to `http://localhost:5000`

## Usage

1. Upload an image of a skin lesion by dragging and dropping or clicking "Choose File"
2. Click "Analyze Image" to get the AI prediction
3. View the results showing the predicted condition and confidence scores

## Model Information

- Uses Swin Transformer architecture (swin_base_patch4_window7_224)
- Trained for 22-class skin disease classification:
  - Acne
  - Actinic Keratosis
  - Benign Tumors
  - Bullous
  - Candidiasis
  - Drug Eruption
  - Eczema
  - Infestations/Bites
  - Lichen
  - Lupus
  - Moles
  - Psoriasis
  - Rosacea
  - Seborrheic Keratoses
  - Skin Cancer
  - Sun/Sunlight Damage
  - Tinea
  - Unknown/Normal
  - Vascular Tumors
  - Vasculitis
  - Vitiligo
  - Warts

## Important Notes

- This is for educational/research purposes only
- Always consult healthcare professionals for medical advice
- Maximum file size: 16MB
- Supported formats: PNG, JPG, JPEG, GIF, BMP

## Configuration

You may need to adjust the following in `app.py`:
- `num_classes`: Number of classes your model was trained on
- `class_names`: Names of the disease classes
- Image preprocessing parameters if different from standard ImageNet normalization