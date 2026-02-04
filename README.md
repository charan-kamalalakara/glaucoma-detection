# AI-Based Glaucoma Detection System using CNN and CDR

## 📌 Project Overview
Glaucoma is a chronic eye disease that damages the optic nerve and can lead to irreversible blindness if not detected early. One of the major challenges in glaucoma diagnosis is the absence of noticeable symptoms in early stages.

This project presents a hybrid glaucoma detection system that combines:
- Deep Learning (Custom CNN) for learning visual patterns from fundus images
- Classical Image Processing to compute the Cup-to-Disc Ratio (CDR), a clinically significant indicator of glaucoma

The system provides both interpretable medical measurements and CNN-based predictions, making it suitable as a decision-support tool.

---

## 🧠 System Architecture

1. Image Preprocessing  
   - Grayscale conversion  
   - Image resizing and normalization  

2. Cup-to-Disc Ratio (CDR) Analysis  
   - Optic disc detection  
   - Optic cup detection  
   - CDR calculation  
   - Rule-based diagnosis  

3. Deep Learning (CNN)  
   - Custom CNN trained on grayscale fundus images  
   - Binary classification: Healthy / Glaucoma  

4. Hybrid Decision System  
   - Combines CNN prediction and CDR-based diagnosis  
   - Final decision prioritizes clinical safety  

5. Graphical User Interface (GUI)  
   - Upload fundus image  
   - Display image, CDR value, CNN probability, and final diagnosis  

---

## 🛠️ Tech Stack

- Programming Language: Python 3.10  
- Deep Learning: TensorFlow / Keras  
- Image Processing: OpenCV  
- Machine Learning Utilities: scikit-learn  
- GUI: Tkinter  
- Visualization: Matplotlib  
- Dataset: Public fundus image datasets (RIGA / ORIGA / Kaggle)  

---

## 📂 Project Structure

GLAUCOMA_DETECTION/
│
├── cdr/
│   ├── disc_cup_segmentation.py
│   ├── batch_cdr_analysis.py
│   └── preprocess_cdr.py
│
├── cnn/
│   ├── cnn_model.py
│   ├── train_cnn.py
│   ├── predict_cnn.py
│   └── glaucoma_cnn_model.h5
│
├── dataset/
│   ├── train/
│   └── test/
│
├── gui.py
├── evaluate.py
├── requirements.txt
└── README.md

---

## ▶️ How to Run the Project

### 1. Install Dependencies
pip install -r requirements.txt

### 2. Train the CNN Model
python cnn/train_cnn.py

### 3. Evaluate the CNN
python evaluate.py

### 4. Run the GUI Application
python gui.py

---

## 📊 Output

- Cup-to-Disc Ratio (CDR)
- CNN-based glaucoma probability
- Final diagnosis: Healthy / Glaucoma
- Visual overlay of optic disc and cup

---

## 🎓 Key Highlights

- Hybrid approach (CNN + CDR)
- Interpretable medical logic
- Modular and clean project structure
- User-friendly graphical interface

---

## ⚠️ Disclaimer
This system is developed for educational and learning purposes only and is not intended for clinical diagnosis.

---

## 👤 Author
Charan K
AI & Data Science Student
