
#!/usr/bin/env python3
"""
train_classifier.py
-------------------
Trains keypoint and point history classifiers for gesture recognition.
"""
import sys
from typing import Tuple
import numpy as np
import tensorflow as tf
from numpy.typing import NDArray
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


class TrainClassifier:  # pylint: disable=too-few-public-methods
    """Train Keypoint Classifier."""

    def __init__(
        self,
        training_mode: str = "",
        file_dir: str = "",
        *,
        num_classes: int = 3,
        batch_size: int = 16,
        epochs: int = 1000,
        history_length: int = 16,
    ) -> None:
        # set the path to the directory containing the dataset
        self.keypoint_csv_path = file_dir + "dataset.csv"
        self.model_save_path = file_dir + "classifier.hdf5"
        self.tflite_save_path = file_dir + "classifier.tflite"

        # common settings
        self.training_mode = training_mode
        self.random_seed = 42
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.epochs = epochs

        # settings for point history classifier
        self.history_length = history_length
        if self.training_mode == "point_history":
            self.model = self._create_point_history_model()
        elif self.training_mode == "keypoint":
            self.model = self._create_keypoint_model()

    def execute(self) -> None:
        """Execute training."""
        x_train, x_test, y_train, y_test = self._load_dataset(self.keypoint_csv_path, self.training_mode)
        print(f"{self.model.summary()}=")
        self._train_model(x_train, y_train, x_test, y_test)

        # evaluate model
        self._print_evaluate_model(x_test, y_test)
        self._print_classification_report(x_test, y_test)

        # convert to tflite
        self._convert_to_tflite(self.tflite_save_path)

    def _load_dataset(self, csv_file: str, training_mode: str) -> Tuple[NDArray, NDArray, NDArray, NDArray]:
        """Load data from csv file."""
        if training_mode == "keypoint":
            x_dataset = np.loadtxt(csv_file, delimiter=",", dtype="float32", usecols=list(range(1, (21 * 3) + 1)))
        elif training_mode == "point_history":
            x_dataset = np.loadtxt(
                csv_file, delimiter=",", dtype="float32", usecols=list(range(1, (self.history_length * 3 * 21) + 1))
            )
        else:
            print("Invalid training mode")
            sys.exit(1)
        y_dataset = np.loadtxt(csv_file, delimiter=",", dtype="int32", usecols=0)
        x_train, x_test, y_train, y_test = train_test_split(
            x_dataset, y_dataset, train_size=0.75, random_state=self.random_seed
        )
        return x_train, x_test, y_train, y_test

    def _create_keypoint_model(self) -> tf.keras.models.Sequential:
        """Create keypoint model."""
        model = tf.keras.models.Sequential(
            [
                tf.keras.layers.Input((21 * 3,)),
                tf.keras.layers.Dropout(0.2),
                tf.keras.layers.Dense(32, activation="relu"),
                tf.keras.layers.Dropout(0.4),
                tf.keras.layers.Dense(10, activation="relu"),
                tf.keras.layers.Dense(self.num_classes, activation="softmax"),
            ]
        )
        return model

    def _create_point_history_model(self) -> tf.keras.models.Sequential:
        """Create point history model."""
        model = tf.keras.models.Sequential(
            [
                tf.keras.layers.Input((self.history_length * 3 * 21,)),
                tf.keras.layers.Dropout(0.2),
                tf.keras.layers.Dense(64, activation="relu"),
                tf.keras.layers.Dropout(0.5),
                tf.keras.layers.Dense(16, activation="relu"),
                tf.keras.layers.Dense(self.num_classes, activation="softmax"),
            ]
        )
        return model

    def _train_model(
        self,
        x_train: NDArray,
        y_train: NDArray,
        x_test: NDArray,
        y_test: NDArray,
    ) -> None:
        """Train model."""
        # callback for model checkpoint
        cp_callback = tf.keras.callbacks.ModelCheckpoint(self.model_save_path, verbose=1, save_weights_only=False)
        # callkback for early stopping
        es_callback = tf.keras.callbacks.EarlyStopping(patience=20, verbose=1)
        self.model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        self.model.fit(
            x_train,
            y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_data=(x_test, y_test),
            callbacks=[cp_callback, es_callback],
        )
        # save current model
        self.model.save(self.model_save_path, include_optimizer=False)

    def _print_evaluate_model(self, x_test: NDArray, y_test: NDArray) -> None:
        val_loss, val_acc = self.model.evaluate(x_test, y_test, batch_size=128)
        print(f"{val_loss}=, {val_acc}=")

    def _print_classification_report(self, x_test: NDArray, y_test: NDArray) -> None:
        y_pred = self.model.predict(x_test)
        y_pred = np.argmax(y_pred, axis=1)
        print("Classification Report")
        print(classification_report(y_test, y_pred))

    def _convert_to_tflite(self, tflite_save_path: str) -> None:
        """Convert model to tflite."""
        # convert to tflite
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_quantized_model = converter.convert()

        # save tflite model
        with open(tflite_save_path, "wb") as tflite_path:
            tflite_path.write(tflite_quantized_model)


if __name__ == "__main__":
    if sys.argv[1] == "keypoint":
        train_classifier = TrainClassifier(
            file_dir="./keypoint_classifier/",
            training_mode="keypoint",
            num_classes=5,
        )
        train_classifier.execute()
    elif sys.argv[1] == "point_history":
        train_classifier = TrainClassifier(
            file_dir="./point_history_classifier/",
            training_mode="point_history",
            num_classes=4,
            history_length=16,
        )
        train_classifier.execute()
    else:
        print("Invalid training mode")
        sys.exit(1)
