import tensorflow as tf
from tensorflow.keras import layers,models
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.activations import linear, relu, sigmoid
from tensorflow.keras.layers import Dense, Input, Conv2D, BatchNormalization, ReLU, MaxPool2D, GlobalAveragePooling2D, Dropout

from tensorflow.keras.initializers import glorot_uniform
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
class SoftmaxModel:
    def __init__(self, X, y):
        self.model = self._Build_model(X)
        self.model.compile(
                        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001))
    def _Build_model(self, X):
        X_input = tf.keras.Input(shape=(20,20,1))
        #block1:64 filters
        x = Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal')(X_input)
        x = BatchNormalization()(x)
        x = ReLU()(x)
        x = Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal')(x)
        x = BatchNormalization()(x)
        x = ReLU()(x)
        x = MaxPool2D(pool_size=(2, 2), strides=2)(x) 
        
        #block2: 128 filters
        x = Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal')(x)
        x = BatchNormalization()(x)
        x = ReLU()(x)
        x = Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal')(x)
        x = BatchNormalization()(x)
        x = ReLU()(x)
        x = MaxPool2D(pool_size=(2, 2), strides=2)(x) 
        
        #block3: 256 filters
        x = Conv2D(256, (3, 3), padding='same', kernel_initializer='he_normal')(x)
        x = BatchNormalization()(x)
        x = ReLU()(x)
        x = Conv2D(256, (3, 3), padding='same', kernel_initializer='he_normal')(x)
        x = BatchNormalization()(x)
        x = ReLU()(x)
        x = MaxPool2D(pool_size=(2, 2), strides=2)(x) 
        
        x = GlobalAveragePooling2D()(x)
        x = Dropout(0.5)(x)
        
        # F = tf.keras.layers.Flatten()(P2)
        outputs = tf.keras.layers.Dense(11)(x)
        model = tf.keras.Model(inputs=X_input, outputs=outputs)
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=64):
        lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1
        )
        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=12, restore_best_weights=True, verbose=1
        )
        return self.model.fit(
            X_train, y_train, validation_data=(X_val, y_val), epochs=epochs, batch_size=batch_size,
                              callbacks=[lr_scheduler,early_stop])
        

    def evaluate(self, X_test, y_test):
        return self.model.evaluate(X_test, y_test)

    def predict(self, X):
        logit=self.model.predict(X)
        prob=tf.nn.softmax(logit).numpy()
        return prob
    
    def classification_report(self, X_test, y_test):
        soft = self.model.predict(X_test)
        y_prob_nn = tf.nn.softmax(soft).numpy() 
        y_pred_nn = y_prob_nn.argmax(axis=1)
        return classification_report(y_test, y_pred_nn)
    def summary(self):
        return self.model.summary()
    def confusion_matrix(self, X_test, y_test): 
        soft = self.model.predict(X_test)
        y_pred = soft.argmax(axis=1)
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6)) # Tăng kích thước lên một chút
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Pastel1",   
            cbar=False,
            linewidths=1,
            linecolor="black",
            xticklabels=list(range(11)), # Hiển thị từ 0-9
            yticklabels=list(range(11))  # Hiển thị từ 0-9
        )
        plt.xlabel("Predicted", fontsize=12, fontweight="bold")
        plt.ylabel("True", fontsize=12, fontweight="bold")
        plt.title("Confusion Matrix (0-9)", fontsize=14, fontweight="bold")
        plt.show()