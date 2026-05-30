from sklearn.svm import SVR
from sklearn.model_selection import cross_val_score, train_test_split, GridSearchCV, learning_curve
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math

# 1. 加载数据
# 确保文件路径正确
dataset = pd.read_csv(r'final_top10_features.csv', sep=',', header=0, encoding='utf-8')
descriptors = dataset.iloc[:, :-1]
y = dataset["Peel_Strength"]

# 2. 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(descriptors, y, test_size=0.3, random_state=12)

# 3. 数据预处理：标准化特征（SVR对缩放非常敏感）
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. 超参数优化
# 注意：对于RBF核，通常不需要再手动做PolynomialFeatures，RBF核已经映射到了无穷维空间
param_grid = {
    'C': [0.1, 1, 10, 50, 100, 200],
    'gamma': [1e-4, 1e-3, 1e-2, 0.1, 1],
    'kernel': ['rbf']
}

grid_search = GridSearchCV(SVR(), param_grid, cv=5, scoring='r2', n_jobs=-1)
grid_search.fit(X_train_scaled, y_train)

# 输出最佳超参数
print("Best parameters:", grid_search.best_params_)

# 使用最佳超参数的模型
best_model = grid_search.best_estimator_

# 5. 预测与评估
y_train_pred = best_model.predict(X_train_scaled)
y_test_pred = best_model.predict(X_test_scaled)

def print_metrics(y_true, y_pred, label):
    print(f"\n{label} 指标:")
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    correlation = np.corrcoef(y_true, y_pred)[0, 1]
    print(f'RMSE: {math.sqrt(mse):.4f}')
    print(f'MAE: {mae:.4f}')
    print(f'R2: {r2:.4f}')
    print(f'相关系数(R): {correlation:.4f}')

print_metrics(y_train, y_train_pred, "训练集")
print_metrics(y_test, y_test_pred, "测试集")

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
plt.xlabel('Experiment (SVR)', fontsize=8)
plt.ylabel('Prediction (SVR)', fontsize=8)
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

# 7. 绘制真正的 R2 学习曲线 (优化原有的重复循环逻辑)
# 通过改变训练样本量来观察模型性能
print("Generating learning curve...")
train_sizes, train_scores, test_scores = learning_curve(
    best_model, X_train_scaled, y_train, cv=5, scoring='r2', 
    train_sizes=np.linspace(0.1, 1.0, 20), n_jobs=-1
)

train_mean = np.mean(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)

plt.figure(figsize=[15, 10])
plt.plot(range(len(train_sizes)), train_mean, c='red', marker='o', label='Train R2')
plt.plot(range(len(train_sizes)), test_mean, c='blue', marker='s', label='Test (CV) R2')
plt.xlabel('Training Progress (Subset Index)')
plt.ylabel('R-squared (R2)')
plt.title('R2 Learning Curve (Model Stability Analysis)')
plt.legend()
plt.grid(True)
plt.show()

## ================= 第二部分：学习曲线（适配 SVR） =================
from scipy.stats import pearsonr
from scipy.interpolate import make_interp_spline
from sklearn.pipeline import Pipeline

# 1. 设置参数
fractions = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] 
n_repeats = 10  

lc_results = {"R2": [], "MAE": [], "RMSE": [], "R": []}

# 从网格搜索结果中提取 SVR 的最佳超参数
best_params = grid_search.best_params_
print(f"\n正在启动性能随数据集大小变化的评估 (SVR)... 最佳参数: {best_params}")

# 注意：这里使用全量数据 dataset，确保变量名与第一部分一致
df_lc = dataset 

for frac in fractions:
    repeat_r2, repeat_mae, repeat_rmse, repeat_r = [], [], [], []
    
    for seed in range(n_repeats):
        # 抽样
        sample_df = df_lc.sample(frac=frac, random_state=seed)
        X_s = sample_df.iloc[:, :-1].values
        y_s = sample_df.iloc[:, -1].values
        
        # 样本量太少时跳过（SVR 交叉验证通常需要一定样本量）
        if len(X_s) < 10:
            continue
            
        x_train_lc, x_test_lc, y_train_lc, y_test_lc = train_test_split(
            X_s, y_s, test_size=0.3, random_state=seed
        )
        
        # 建立与第一部分一致的 Pipeline
        lc_pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('svr', SVR(
                C=best_params['C'], 
                gamma=best_params['gamma'], 
                kernel=best_params['kernel']
            ))
        ])
        
        lc_pipeline.fit(x_train_lc, y_train_lc)
        y_pred_lc = lc_pipeline.predict(x_test_lc)
        
        # 指标计算
        repeat_r2.append(r2_score(y_test_lc, y_pred_lc))
        repeat_mae.append(mean_absolute_error(y_test_lc, y_pred_lc))
        repeat_rmse.append(np.sqrt(mean_squared_error(y_test_lc, y_pred_lc)))
        
        if len(y_test_lc) > 1:
            corr_val, _ = pearsonr(y_test_lc, y_pred_lc)
            repeat_r.append(corr_val if not np.isnan(corr_val) else 0)
        else:
            repeat_r.append(0)

    # 取平均值并存入结果
    lc_results["R2"].append(max(0, np.mean(repeat_r2)) if repeat_r2 else 0)
    lc_results["MAE"].append(np.mean(repeat_mae) if repeat_mae else 0)
    lc_results["RMSE"].append(np.mean(repeat_rmse) if repeat_rmse else 0)
    lc_results["R"].append(max(0, np.mean(repeat_r)) if repeat_r else 0)

fig, ax1 = plt.subplots(figsize=(2.25, 1.8))

# --- 平滑处理函数 ---
x_raw = np.array([f * 100 for f in fractions])
x_smooth = np.linspace(x_raw.min(), x_raw.max(), 300)

def smooth_data(x, y):
    spl = make_interp_spline(x, y, k=3)
    return spl(x_smooth)

# 左轴绘制 R2 和 R
ax1.set_xlabel('Data Used (%)', fontsize=8)
ax1.set_ylabel('R² and R(SVR)', color='black', fontsize=8)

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
ax2.set_ylabel('MAE and RMSE(SVR)', color='black', fontsize=8)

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
ax1.legend(lines, labels, loc='lower right', fontsize=5, frameon=False, 
           framealpha=0.8, ncol=2, columnspacing=0.5, handlelength=1.5)

# 3. 保存结果 (1200 DPI TIFF)
plt.tight_layout(pad=0.2)
output_path_lc = r'Learning_Curve_Smoothed.tiff'
plt.savefig(output_path_lc, dpi=1200, bbox_inches='tight', 
            pil_kwargs={"compression": "tiff_lzw"})

print(f"符合ACS标准的平滑学习曲线已保存至: {output_path_lc}")
plt.show()