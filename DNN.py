import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras import regularizers
from scipy.interpolate import make_interp_spline  # 用于平滑曲线
import os

# 1. 环境配置
if not tf.executing_eagerly():
    tf.compat.v1.enable_eager_execution()

# 2. 数据读取与预处理
file_path = r'final_top10_features.csv'
dataset = pd.read_csv(file_path, sep=',', header=0, encoding='utf-8')

X = dataset.iloc[:, :-1]
y = dataset["Peel_Strength"]

X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=12)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

# 3. 模型构建 (针对过拟合进行了调参优化)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)), # 修正后的输入层
    tf.keras.layers.Dense(64, activation='relu', 
                         kernel_regularizer=regularizers.l2(0.01)),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(32, activation='relu', 
                         kernel_regularizer=regularizers.l2(0.01)),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1)
])

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005), 
              loss="mse", 
              metrics=['mae'])

# 4. 训练策略优化
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', 
    patience=100, 
    restore_best_weights=True,
    verbose=1
)

print("开始主模型训练...")
history = model.fit(
    X_train, y_train, 
    epochs=2000, 
    batch_size=32, 
    validation_split=0.2, 
    callbacks=[early_stop],
    verbose=1
)

# 5. 模型预测与评估
y_train_pred = model.predict(X_train).flatten()
y_test_pred = model.predict(X_test).flatten()

def print_metrics(y_true, y_pred, label):
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    r_val = np.corrcoef(y_true, y_pred)[0, 1]
    print(f"\n[{label}] 评价指标:")
    print(f"RMSE: {np.sqrt(mse):.4f}")
    print(f"MAE : {mae:.4f}")
    print(f"R2  : {r2:.4f}")
    print(f"R   : {r_val:.4f}")
    return r2

r2_test = print_metrics(y_test, y_test_pred, "测试集")
print_metrics(y_train, y_train_pred, "训练集")

model.save(f"best_dnn_model_r2_{round(r2_test, 3)}.h5")

# 6. 可视化主模型
plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss Progression')
plt.xlabel('Epochs')
plt.ylabel('MSE Loss')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# 1. 确保环境参数符合 ACS 要求 (Helvetica/Arial, 刻度向内)
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica'],
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'pdf.fonttype': 42
})
# 2. 绘图逻辑
plt.figure(figsize=(2.25, 1.8)) # 严格按照您的要求尺寸 (2.25, 1.8)
# 调整点大小 s=10, 增加 edgecolors 提升对比度以符合投稿要求
plt.scatter(y_train, y_train_pred, alpha=0.8, c='magenta', marker='^', s=10, 
            label='Train', edgecolors='k', linewidths=0.2)
plt.scatter(y_test, y_test_pred, alpha=0.8, c='mediumturquoise', marker='o', s=10, 
            label='Test', edgecolors='k', linewidths=0.2)
# 参考线 (>= 0.5pt)
plt.plot([0, max(y_test)], [0, max(y_test)], 'k--', lw=0.8, label='y = x')
# 标签字号 (>= 4.5pt)
plt.xlabel('Experiment (DNN)', fontsize=8)
plt.ylabel('Prediction (DNN)', fontsize=8)
# 图例优化 (防止遮挡，去掉边框)
plt.legend(fontsize=6, loc='upper left', frameon=False)
# 坐标轴与刻度
plt.xlim(0, max(y_test) + 0.1)
plt.ylim(0, max(y_test) + 0.1)
plt.tick_params(labelsize=7)
plt.tight_layout(pad=0.2)
# 3. 修正后的保存命令：使用 pil_kwargs 解决 TypeError
plt.savefig('R2_Actual_vs_Predicted.tiff', 
            dpi=1200, 
            pil_kwargs={"compression": "tiff_lzw"})
plt.show()
# ==========================================================
# 后半部分：DNN 性能随数据集大小变化的平滑曲线图
# ==========================================================

# 定义平滑函数
def smooth_curve(x, y):
    x = np.array(x)
    y = np.array(y)
    x_new = np.linspace(x.min(), x.max(), 300)
    spl = make_interp_spline(x, y, k=3)
    y_new = spl(x_new)
    return x_new, y_new

# 1. 设置参数
fractions = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] 
n_repeats = 5  
epochs_lc = 1000 

lc_results = {"R2": [], "MAE": [], "RMSE": [], "R": []}

def build_dnn_model_lc(input_dim):
    m = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)), 
        tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.01)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.01)),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(1)
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005), loss="mse")
    return m

print("\n启动 DNN 学习曲线评估...")

for frac in fractions:
    repeat_r2, repeat_mae, repeat_rmse, repeat_r = [], [], [], []
    print(f"当前进度: 正在处理 {int(frac*100)}% 的数据量...")
    
    for seed in range(n_repeats):
        sample_df = dataset.sample(frac=frac, random_state=seed)
        if len(sample_df) < 20: continue
        
        X_s = sample_df.iloc[:, :-1]
        y_s = sample_df.iloc[:, -1]
        
        x_train_lc, x_test_lc, y_train_lc, y_test_lc = train_test_split(
            X_s, y_s, test_size=0.3, random_state=seed
        )
        
        sc = StandardScaler()
        x_train_scaled = sc.fit_transform(x_train_lc)
        x_test_scaled = sc.transform(x_test_lc)
        
        dnn_lc = build_dnn_model_lc(x_train_scaled.shape[1])
        stop_cb = tf.keras.callbacks.EarlyStopping(monitor='loss', patience=30, restore_best_weights=True)
        
        dnn_lc.fit(x_train_scaled, y_train_lc, epochs=epochs_lc, batch_size=32, verbose=0, callbacks=[stop_cb])
        
        y_pred_lc = dnn_lc.predict(x_test_scaled, verbose=0).flatten()
        
        repeat_r2.append(r2_score(y_test_lc, y_pred_lc))
        repeat_mae.append(mean_absolute_error(y_test_lc, y_pred_lc))
        repeat_rmse.append(np.sqrt(mean_squared_error(y_test_lc, y_pred_lc)))
        
        corr = np.corrcoef(y_test_lc, y_pred_lc)[0, 1]
        repeat_r.append(corr if not np.isnan(corr) else 0)

    # 存入平均值 (R2确保不低于0以便插值平稳)
    lc_results["R2"].append(max(0, np.mean(repeat_r2)))
    lc_results["MAE"].append(np.mean(repeat_mae))
    lc_results["RMSE"].append(np.mean(repeat_rmse))
    lc_results["R"].append(np.mean(repeat_r))

# 2. 绘制平滑学习曲线
fig, ax1 = plt.subplots(figsize=(2.25, 1.8))

# --- 平滑处理函数 ---
x_raw = np.array([f * 100 for f in fractions])
x_smooth = np.linspace(x_raw.min(), x_raw.max(), 300)

def smooth_data(x, y):
    spl = make_interp_spline(x, y, k=3)
    return spl(x_smooth)

# 左轴绘制 R2 和 R
ax1.set_xlabel('Data Used (%)', fontsize=8)
ax1.set_ylabel('R² and R(DNN)', color='black', fontsize=8)

# 绘制平滑线 (使用不同线型满足 Accessibility 要求) + 原始点 (减小标记大小)
# R2: 实线 + 圆点
line1 = ax1.plot(x_smooth, smooth_data(x_raw, lc_results["R2"]), 
                 color='crimson', linestyle='-', linewidth=1, label='R²')
ax1.plot(x_raw, lc_results["R2"], 'o', color='crimson', markersize=2.5, markeredgewidth=0.3)

# R: 虚线 + 方块
line2 = ax1.plot(x_smooth, smooth_data(x_raw, lc_results["R"]), 
                 color='darkgreen', linestyle='--', linewidth=1, label='R')
ax1.plot(x_raw, lc_results["R"], 's', color='darkgreen', markersize=2.5, markeredgewidth=0.3)

ax1.set_ylim(0, 1.1)  
ax1.tick_params(axis='both', labelsize=7)
ax1.grid(True, linestyle=':', alpha=0.4) # 将网格线调细

# 右轴绘制 MAE 和 RMSE
ax2 = ax1.twinx()
ax2.set_ylabel('MAE and RMSE(DNN)', color='black', fontsize=8)

# MAE: 点线 + 上三角
line3 = ax2.plot(x_smooth, smooth_data(x_raw, lc_results["MAE"]), 
                 color='royalblue', linestyle=':', linewidth=1, label='MAE')
ax2.plot(x_raw, lc_results["MAE"], '^', color='royalblue', markersize=3, markeredgewidth=0.3)

# RMSE: 点划线 + 菱形
line4 = ax2.plot(x_smooth, smooth_data(x_raw, lc_results["RMSE"]), 
                 color='darkorange', linestyle='-.', linewidth=1, label='RMSE')
ax2.plot(x_raw, lc_results["RMSE"], 'd', color='darkorange', markersize=3, markeredgewidth=0.3)

# 设置右侧Y轴范围
max_error = max(max(lc_results["MAE"]), max(lc_results["RMSE"]))
ax2.set_ylim(0, max_error * 1.2) 
ax2.tick_params(axis='y', labelsize=7)

# 合并图例：在 2.25in 宽度下，图例需非常精简
lines = line1 + line2 + line3 + line4
labels = [l.get_label() for l in lines]
# 使用 ncol=2 节省空间，frameon=False 减少视觉干扰
ax1.legend(lines, labels, loc='upper right', fontsize=5, frameon=False, 
           framealpha=0.8, ncol=2, columnspacing=0.5, handlelength=1.5)

# 3. 保存结果 (1200 DPI TIFF)
plt.tight_layout(pad=0.2)
output_path_lc = r'Learning_Curve_Smoothed.tiff'
plt.savefig(output_path_lc, dpi=1200, bbox_inches='tight', 
            pil_kwargs={"compression": "tiff_lzw"})

print(f"符合ACS标准的平滑学习曲线已保存至: {output_path_lc}")
plt.show()