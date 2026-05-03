import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
import os

os.makedirs('models', exist_ok=True)

FEATURE_RANGES = {
    'battery': (2000, 7000),
    'ram': (2, 16),
    'storage': (16, 1024),
    'camera': (8, 108),
    'screen_size': (5.0, 7.0),
    'cores': (4, 12),
    'weight': (130, 250),
    'years_old': (0, 4)
}

def generate_mock_data(n_samples=10000, random_state=42):
    np.random.seed(random_state)
    
    battery = np.random.uniform(2000, 7000, n_samples)
    ram = np.random.choice([2, 3, 4, 6, 8, 12, 16], n_samples)
    storage = np.random.choice([16, 32, 64, 128, 256, 512, 1024], n_samples)
    camera = np.random.uniform(8, 108, n_samples)
    screen_size = np.random.uniform(5.0, 7.0, n_samples)
    cores = np.random.choice([4, 6, 8, 12], n_samples)
    weight = np.random.uniform(130, 250, n_samples)
    years_old = np.random.randint(0, 5, n_samples)
    
    base_price = 500
    price = (
        base_price +
        (battery - 2000) / 5000 * 1500 +
        (ram - 2) / 14 * 3000 +
        (np.log2(storage / 16)) / 6 * 1500 +
        (camera - 8) / 100 * 800 +
        (screen_size - 5.0) / 2.0 * 500 +
        (cores - 4) / 8 * 600 +
        (250 - weight) / 120 * 200 +
        (4 - years_old) / 4 * 2000 +
        np.random.normal(0, 300, n_samples)
    )
    
    price = np.maximum(price, 500)
    price = np.minimum(price, 8000)
    
    def get_price_range(p):
        if p < 1000:
            return 0
        elif p < 2500:
            return 1
        elif p < 4500:
            return 2
        else:
            return 3
    
    price_range = np.array([get_price_range(p) for p in price])
    
    data = pd.DataFrame({
        'battery': battery,
        'ram': ram,
        'storage': storage,
        'camera': camera,
        'screen_size': screen_size,
        'cores': cores,
        'weight': weight,
        'years_old': years_old,
        'price_range': price_range,
        'actual_price': price
    })
    
    return data

def build_model(input_shape, num_classes=4):
    model = Sequential([
        Dense(64, activation='relu', input_shape=(input_shape,)),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def main():
    print("生成模拟数据...")
    data = generate_mock_data()
    print(f"生成了 {len(data)} 条数据。")
    print("\n价格档次分布:")
    print(data['price_range'].value_counts().sort_index())
    
    X = data.drop('price_range', axis=1)
    y = data['price_range']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("\n标准化数据...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    y_train_categorical = to_categorical(y_train, 4)
    y_test_categorical = to_categorical(y_test, 4)
    
    print("\n构建模型...")
    model = build_model(input_shape=X_train_scaled.shape[1])
    model.summary()
    
    print("\n训练模型...")
    history = model.fit(
        X_train_scaled, y_train_categorical,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )
    
    print("\n评估模型...")
    y_pred = model.predict(X_test_scaled)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    accuracy = accuracy_score(y_test, y_pred_classes)
    cm = confusion_matrix(y_test, y_pred_classes)
    
    print(f"\n测试集准确率: {accuracy:.4f}")
    print("\n混淆矩阵:")
    print(cm)
    
    print("\n保存模型和相关文件...")
    model.save('models/phone_price_model.keras')
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump({
        'X_test': X_test,
        'X_test_scaled': X_test_scaled,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_pred_classes': y_pred_classes,
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'feature_names': X.columns.tolist(),
        'feature_ranges': FEATURE_RANGES,
        'training_history': {
            'accuracy': history.history['accuracy'],
            'val_accuracy': history.history['val_accuracy'],
            'loss': history.history['loss'],
            'val_loss': history.history['val_loss']
        }
    }, 'models/evaluation_data.pkl')
    
    print("\n所有文件已保存到 models/ 目录下。")
    print("训练完成！")

if __name__ == '__main__':
    main()
