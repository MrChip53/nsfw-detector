import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf
import tf2onnx
import tensorflow_hub as hub
import urllib.request

def main():
    model_filename = "saved_model.h5"
    onnx_filename = "nsfw_model.onnx"
    zip_filename = "mobilenet_v2_140_224.1.zip"
    
    if not os.path.exists(model_filename):
        print("Downloading Keras model...")
        url = "https://github.com/GantMan/nsfw_model/releases/download/1.2.0/mobilenet_v2_140_224.1.zip"
        urllib.request.urlretrieve(url, zip_filename)
        print("Download complete.")

        import zipfile
        with zipfile.ZipFile(zip_filename, 'r') as zip_ref:
            zip_ref.extractall(".")
        print("Extraction complete.")

    print("Loading Keras model into memory...")
    with tf.keras.utils.custom_object_scope({'KerasLayer': hub.KerasLayer}):
        model = tf.keras.models.load_model("./mobilenet_v2_140_224/" + model_filename)

    print("Preparing input signature...")
    input_signature = [tf.TensorSpec(model.inputs[0].shape, model.inputs[0].dtype, name='input')]

    print("Converting model to ONNX format (this may take a moment)...")
    onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature, opset=13)

    with open(onnx_filename, "wb") as f:
        f.write(onnx_model.SerializeToString())
        
    print(f"Success! Model saved as {onnx_filename}")

if __name__ == "__main__":
    main()