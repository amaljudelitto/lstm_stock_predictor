import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

from data_loader import load_and_prepare_data
from model import train_and_predict

if __name__ == "__main__":
    symbol = "TCS.NS"
    df, X_train, y_train, X_test, y_test, scaler = load_and_prepare_data(symbol)
    model, predictions = train_and_predict(X_train, y_train, X_test)

    y_test_rescaled = scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
    predictions_rescaled = scaler.inverse_transform(predictions).ravel()

    rmse = np.sqrt(mean_squared_error(y_test_rescaled, predictions_rescaled))
    mae = mean_absolute_error(y_test_rescaled, predictions_rescaled)

    actual_dir = np.sign(np.diff(y_test_rescaled))
    pred_dir = np.sign(np.diff(predictions_rescaled))
    dir_acc = np.mean(actual_dir == pred_dir) * 100

    print(f"Test RMSE: {rmse:.2f} | MAE: {mae:.2f} | Directional Accuracy: {dir_acc:.1f}%")

    plt.figure(figsize=(10, 5))
    plt.plot(y_test_rescaled, label="Actual")
    plt.plot(predictions_rescaled, label="Predicted")
    plt.title(f"{symbol} Stock Price Prediction")
    plt.legend()
    plt.tight_layout()
    plt.savefig("prediction_plot.png")
    plt.show()
