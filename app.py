import os
import torch
import torch.nn as nn
from flask import Flask, request, render_template, jsonify
from PIL import Image
import torchvision.transforms as transforms
from werkzeug.utils import secure_filename
import timm

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create uploads directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Define allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Load the model
class SkinDiseaseModel:
    def __init__(self, model_path, num_classes=22):  # Updated for 22 classes
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = timm.create_model('swin_base_patch4_window7_224', pretrained=False, num_classes=num_classes)
        
        # Load the trained weights
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint)
        self.model.to(self.device)
        self.model.eval()
        
        # Define image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Define class names for 22-class skin disease dataset
        self.class_names = [
            'Acne',
            'Actinic Keratosis',
            'Benign Tumors',
            'Bullous',
            'Candidiasis',
            'Drug Eruption',
            'Eczema',
            'Infestations/Bites',
            'Lichen',
            'Lupus',
            'Moles',
            'Psoriasis',
            'Rosacea',
            'Seborrheic Keratoses',
            'Skin Cancer',
            'Sun/Sunlight Damage',
            'Tinea',
            'Unknown/Normal',
            'Vascular Tumors',
            'Vasculitis',
            'Vitiligo',
            'Warts'
        ]
    
    def predict(self, image_path):
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence, predicted_class = torch.max(probabilities, 0)
            
        return {
            'predicted_class': self.class_names[predicted_class.item()],
            'confidence': confidence.item(),
            'all_probabilities': {
                self.class_names[i]: prob.item() 
                for i, prob in enumerate(probabilities)
            }
        }

# Initialize model
model = SkinDiseaseModel('best_swin_skin.pth')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Make prediction
            result = model.predict(filepath)
            
            # Clean up uploaded file
            os.remove(filepath)
            
            return jsonify(result)
        
        except Exception as e:
            # Clean up uploaded file in case of error
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': f'Prediction failed: {str(e)}'}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)