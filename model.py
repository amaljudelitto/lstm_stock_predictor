from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, LSTM
from tensorflow.keras.models import Sequential


def train_and_predict(X_train, y_train, X_test):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1),
    ])

    model.compile(optimizer="adam", loss="mean_squared_error")

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
    )

    model.fit(
        X_train,
        y_train,
        epochs=80,
        batch_size=32,
        validation_split=0.15,
        shuffle=False,
        callbacks=[early_stop],
        verbose=0,
    )

    predictions = model.predict(X_test, verbose=0)
    return model, predictions
