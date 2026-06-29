import tensorflow as tf
import numpy as np


MODEL_PATH = "models/mnist_cnn.keras"


def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model


def load_test_image(index=0):
    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    image = x_test[index]
    label = y_test[index]

    image = image.astype("float32") / 255.0
    image = image.reshape(1, 28, 28, 1)

    return image, label


def predict_digit(model, image):
    predictions = model.predict(image)
    predicted_digit = np.argmax(predictions[0])
    confidence = predictions[0][predicted_digit]

    return predicted_digit, confidence


def main():
    model = load_model()

    image, label = load_test_image(index=0)

    predicted_digit, confidence = predict_digit(model, image)

    print(f"Predicted digit: {predicted_digit}")
    print(f"True label: {label}")
    print(f"Confidence: {confidence:.4f}")


if __name__ == "__main__":
    main()
