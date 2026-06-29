#!/usr/bin/env python3
"""
train.py

读取包括经纬度的特征表，训练随机森林，并可选地把经纬度也作为输入特征。
"""
import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

PROCESSED_DIR = 'data/processed'
MODEL_DIR = 'models'


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 1. 读取特征数据（Parquet 或 CSV 均可）
    feat_path = os.path.join(PROCESSED_DIR, 'hab_features_2024.parquet')
    df = pd.read_parquet(feat_path)  # 或者 pd.read_csv(...)

    # 2. 过滤掉缺失值
    # 确保所有模型输入列（包括经纬度）都不为 NaN
    df = df.dropna(subset=['Latitude', 'Longitude', 'NDCI', 'NDVI', 'NDWI', 'Temp', 'Label'])

    # 3. 准备特征矩阵 X 和标签 y
    # 这里把经纬度也当作两个额外特征
    features = ['Latitude', 'Longitude', 'NDCI', 'NDVI', 'NDWI', 'Temp']
    X = df[features].values
    y = df['Label'].values

    # 4. 如果想做空间留一块验证（可选），可以先把样本按经纬度分层：
    #    这里示例用随机划分；如果需要“空间交叉验证”，建议用 GeoPandas 先把点聚类成若干网格/多边形，然后按网格做分组。
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 5. 训练随机森林
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    # 6. 验证集评估（可选打印一下准确率）
    val_score = rf.score(X_val, y_val)
    print(f'验证集准确率: {val_score:.4f}')

    # 7. 保存模型
    model_path = os.path.join(MODEL_DIR, 'rf_hab_model_with_latlon.pkl')
    joblib.dump(rf, model_path)
    print(f'模型（包含经纬度特征）已保存到 {model_path}')


if __name__ == '__main__':
    main()
