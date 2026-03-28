from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import os
import base64
import time

app = Flask(__name__)

# Load Model
MODEL_PATH = 'pomegranate_model.keras'
model = tf.keras.models.load_model(MODEL_PATH)

UPLOAD_FOLDER = 'static/uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

def process_and_predict(image_path):
    """Core AI Logic"""
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=(224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    prediction = model.predict(img_array)[0][0]
    
    # 0 = Bad (B comes first), 1 = Good (G comes second)
    if prediction > 0.5:
        return "GOOD POMEGRANATE", f"{prediction * 100:.2f}%"
    else:
        return "BAD POMEGRANATE", f"{(1 - prediction) * 100:.2f}%"

@app.route("/", methods=['GET', 'POST'])
def index():
    # This part captures results sent from the webcam redirect
    label = request.args.get('label')
    conf = request.args.get('conf')
    img = request.args.get('img')

    if request.method == 'POST':
        file = request.files.get('file')
        if file:
            path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(path)
            label, conf = process_and_predict(path)
            return render_template("index.html", label=label, conf=conf, img=path)
            
    return render_template("index.html", label=label, conf=conf, img=img)

@app.route("/webcam_capture", methods=['POST'])
def webcam_capture():
    try:
        data = request.get_json()
        image_data = data['image'].split(",")[1]
        
        filename = f"webcam_{int(time.time())}.jpg"
        path = os.path.join(UPLOAD_FOLDER, filename)
        
        with open(path, "wb") as f:
            f.write(base64.b64decode(image_data))
            
        label, conf = process_and_predict(path)
        
        return jsonify({
            "status": "success",
            "label": label,
            "conf": conf,
            "img": path
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)