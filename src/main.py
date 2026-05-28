import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import shuffle
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


DATA_PATH = "data/subset_balanced.parquet"
MODEL_PATH = "hybrid_cnn_model.h5"

TARGET_COLUMN = "MappedClassLabel"
SAMPLE_SIZE = 20000
EPOCHS = 15
BATCH_SIZE = 128


def load_dataset():
    print("Loading Parquet dataset...")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at: {DATA_PATH}")

    data = pd.read_parquet(DATA_PATH)

    print("Dataset loaded successfully!")
    print("Dataset shape:", data.shape)

    return data


def explore_dataset(data):
    print("\n--- Dataset Info ---")
    print(data.info())

    print("\n--- Columns in the Dataset ---")
    print(data.columns.tolist())

    print("\n--- Checking for Missing Values ---")
    print(data.isnull().sum())

    print("\n--- Checking for Duplicates ---")
    print(f"Duplicate rows: {data.duplicated().sum()}")

    print("\n--- First Five Rows ---")
    print(data.head())


def prepare_data(data):
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"{TARGET_COLUMN} column not found in dataset.")

    print("\n--- Original Class Distribution ---")
    print(data[TARGET_COLUMN].value_counts())

    data = data.sample(
        n=min(SAMPLE_SIZE, len(data)),
        random_state=42
    )

    print("\n--- Sample Dataset Shape ---")
    print(data.shape)

    print("\n--- Sample Class Distribution ---")
    print(data[TARGET_COLUMN].value_counts())

    X = data.drop(columns=[TARGET_COLUMN])
    y = data[TARGET_COLUMN]

    print("\n--- Checking for Non-Numeric Columns ---")
    non_numeric_columns = X.select_dtypes(include=["object", "category"]).columns

    if len(non_numeric_columns) > 0:
        print(f"Found non-numeric columns: {list(non_numeric_columns)}")
        X = X.drop(columns=non_numeric_columns)
        print("Non-numeric columns removed.")
    else:
        print("No non-numeric columns found.")

    X = X.fillna(0)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    print("\n--- Split Data Shapes ---")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape: {y_test.shape}")

    print("\n--- Class Distribution in Training Set ---")
    print(y_train.value_counts())

    print("\n--- Class Distribution in Testing Set ---")
    print(y_test.value_counts())

    print("\n--- Scaling Features ---")
    scaler = MinMaxScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Features scaled successfully!")

    print("\n--- Reshaping Data for CNN ---")
    X_train_cnn = np.expand_dims(X_train_scaled, axis=-1)
    X_test_cnn = np.expand_dims(X_test_scaled, axis=-1)

    y_train = np.array(y_train)
    y_test = np.array(y_test)

    print(f"Shape of X_train_cnn: {X_train_cnn.shape}")
    print(f"Shape of X_test_cnn: {X_test_cnn.shape}")

    print("\n--- Data Readiness Checklist ---")
    print("Missing values in X_train:", np.isnan(X_train_scaled).sum())
    print("Missing values in X_test:", np.isnan(X_test_scaled).sum())
    print("Data type of X_train_cnn:", X_train_cnn.dtype)
    print("Data type of X_test_cnn:", X_test_cnn.dtype)
    print(f"Shape of y_train: {y_train.shape}")
    print(f"Shape of y_test: {y_test.shape}")

    print("\n--- Shuffling Training Data ---")
    X_train_cnn, y_train = shuffle(
        X_train_cnn,
        y_train,
        random_state=42
    )

    print("Training data shuffled successfully!")
    print("\nData is ready for CNN training!")

    return X_train_cnn, X_test_cnn, y_train, y_test


def build_cnn_model(input_shape, num_classes):
    print("\n--- Building CNN Model ---")

    model = Sequential([
        Conv1D(
            filters=64,
            kernel_size=3,
            activation="relu",
            input_shape=input_shape
        ),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),

        Conv1D(
            filters=128,
            kernel_size=3,
            activation="relu"
        ),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.4),

        Conv1D(
            filters=256,
            kernel_size=3,
            activation="relu"
        ),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.5),

        Flatten(),

        Dense(256, activation="relu"),
        Dropout(0.5),

        Dense(128, activation="relu"),
        Dropout(0.4),

        Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    return model


def train_model(model, X_train, y_train, X_test, y_test):
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.1,
        patience=3,
        min_lr=1e-6
    )

    print("\n--- Training Model ---")

    history = model.fit(
        X_train,
        y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_test, y_test),
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )

    print("\nTraining completed!")

    return history


def evaluate_model(model, X_test, y_test):
    print("\n--- Evaluating the Model ---")

    test_loss, test_accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=1
    )

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    print("\n--- Generating Predictions ---")
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    class_labels = [str(cls) for cls in np.unique(y_test)]

    print("\n--- Classification Report ---")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=class_labels,
            zero_division=0
        )
    )

    print("\n--- Confusion Matrix ---")
    conf_matrix = confusion_matrix(y_test, y_pred)

    ConfusionMatrixDisplay(
        confusion_matrix=conf_matrix,
        display_labels=np.unique(y_test)
    ).plot(cmap="Blues")

    plt.title("Confusion Matrix")
    plt.show()

    print("\n--- Additional Metrics ---")

    precision = np.diag(conf_matrix) / np.maximum(
        np.sum(conf_matrix, axis=0),
        1
    )

    recall = np.diag(conf_matrix) / np.maximum(
        np.sum(conf_matrix, axis=1),
        1
    )

    f1_scores = 2 * (precision * recall) / np.maximum(
        precision + recall,
        1e-10
    )

    print("Precision per class:", precision)
    print("Recall per class:", recall)
    print("F1 Score per class:", f1_scores)

    print("\nOverall Metrics:")
    print(f"Average Precision: {np.mean(precision):.2f}")
    print(f"Average Recall: {np.mean(recall):.2f}")
    print(f"Average F1 Score: {np.mean(f1_scores):.2f}")


def main():
    data = load_dataset()

    explore_dataset(data)

    X_train, X_test, y_train, y_test = prepare_data(data)

    input_shape = (X_train.shape[1], 1)
    num_classes = len(np.unique(y_train))

    model = build_cnn_model(input_shape, num_classes)

    train_model(
        model,
        X_train,
        y_train,
        X_test,
        y_test
    )

    model.save(MODEL_PATH)
    print(f"\nModel saved successfully at: {MODEL_PATH}")

    evaluate_model(
        model,
        X_test,
        y_test
    )

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()