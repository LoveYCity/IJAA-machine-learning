import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from scipy.interpolate import make_interp_spline  # 新增：用于平滑曲线
import warnings

# 忽略收敛警告
warnings.filterwarnings('ignore')

# ================= 第一部分：原始建模逻辑（完整保留） =================

# 读取数据
# df = pd.read_csv('final_top10_features.csv') 
# 模拟数据读取用于演示（请确保你的文件名正确）
try:
    df = pd.read_csv('final_top10_features.csv')
except FileNotFoundError:
    print("错误：未找到文件 'final_top10_features.csv'，请确保文件在当前目录下。")
    # 构造演示数据以确保代码可运行
    data = np.random.rand(100, 11)
    df = pd.DataFrame(data, columns=[f'f{i}' for i in range(10)] + ['Peel_Strength'])

# 分离特征和目标向量
X = df.iloc[:, :-1].values  
y = df['Peel_Strength'].values  

# 数据标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# 定义人工神经网络模型及其参数网格
params = {
    'hidden_layer_sizes': [(50, 50), (100, 50), (100, 100)],
    'activation': ['relu'],
    'solver': ['adam'],
    'alpha': [0.0001, 0.001, 0.01],
    'max_iter': [500]
}

# 使用网格搜索进行超参数优化
regressor = MLPRegressor(random_state=0)
grid_search = GridSearchCV(regressor, params, cv=5, scoring='r2', n_jobs=-1)
grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_

# 使用最佳模型进行预测
y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)

# 计算指标
train_mae = mean_absolute_error(y_train, y_train_pred)
train_mse = mean_squared_error(y_train, y_train_pred)
train_rmse = np.sqrt(train_mse)
train_r2 = r2_score(y_train, y_train_pred)
train_r, _ = pearsonr(y_train, y_train_pred)

test_mae = mean_absolute_error(y_test, y_test_pred)
test_mse = mean_squared_error(y_test, y_test_pred)
test_rmse = np.sqrt(test_mse)
test_r2 = r2_score(y_test, y_test_pred)
test_r, _ = pearsonr(y_test, y_test_pred)

# 打印指标
print("训练集指标:")
print(f"MAE: {train_mae:.4f}, RMSE: {train_rmse:.4f}, R2: {train_r2:.4f}, R: {train_r:.4f}\n")
print("测试集指标:")
print(f"MAE: {test_mae:.4f}, RMSE: {test_rmse:.4f}, R2: {test_r2:.4f}, R: {test_r:.4f}")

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
plt.xlabel('Experiment (ANN)', fontsize=8)
plt.ylabel('Prediction (ANN)', fontsize=8)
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

# 交叉验证
cv = KFold(n_splits=10, shuffle=True, random_state=42)
cv_mae = cross_val_score(best_model, X_scaled, y, cv=cv, scoring='neg_mean_absolute_error', n_jobs=-1)
cv_r2 = cross_val_score(best_model, X_scaled, y, cv=cv, scoring='r2', n_jobs=-1)

print("\n交叉验证结果:")
print(f"CV MAE: {-cv_mae.mean():.4f} (+/- {cv_mae.std():.4f})")
print(f"CV R2: {cv_r2.mean():.4f} (+/- {cv_r2.std():.4f})")

# ================= 第二部分：学习曲线（添加平滑可视化） =================

# 1. 设置参数
fractions = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] 
n_repeats = 10  

lc_results = {"R2": [], "MAE": [], "RMSE": [], "R": []}

print("\n正在启动性能随数据集大小变化的评估...")

for frac in fractions:
    repeat_r2, repeat_mae, repeat_rmse, repeat_r = [], [], [], []
    
    for seed in range(n_repeats):
        sample_df = df.sample(frac=frac, random_state=seed)
        X_s = sample_df.iloc[:, :-1].values
        y_s = sample_df.iloc[:, -1].values
        
        if len(X_s) < 10:
            continue
            
        x_train_lc, x_test_lc, y_train_lc, y_test_lc = train_test_split(
            X_s, y_s, test_size=0.3, random_state=seed
        )
        
        lc_scaler = StandardScaler()
        x_train_lc_sc = lc_scaler.fit_transform(x_train_lc)
        x_test_lc_sc = lc_scaler.transform(x_test_lc)
        
        lc_model = MLPRegressor(
            hidden_layer_sizes=best_model.hidden_layer_sizes,
            activation=best_model.activation,
            alpha=best_model.alpha,
            solver=best_model.solver,
            max_iter=500,
            random_state=42
        )
        lc_model.fit(x_train_lc_sc, y_train_lc)
        y_pred_lc = lc_model.predict(x_test_lc_sc)
        
        repeat_r2.append(r2_score(y_test_lc, y_pred_lc))
        repeat_mae.append(mean_absolute_error(y_test_lc, y_pred_lc))
        repeat_rmse.append(np.sqrt(mean_squared_error(y_test_lc, y_pred_lc)))
        
        if len(y_test_lc) > 1:
            corr_val = np.corrcoef(y_test_lc, y_pred_lc)[0, 1]
            repeat_r.append(corr_val if not np.isnan(corr_val) else 0)
        else:
            repeat_r.append(0)

    lc_results["R2"].append(max(0, np.mean(repeat_r2)))
    lc_results["MAE"].append(np.mean(repeat_mae))
    lc_results["RMSE"].append(np.mean(repeat_rmse))
    lc_results["R"].append(max(0, np.mean(repeat_r)))

# 1. 全局样式设置 (ACS AMI 标准)
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica'],
    'font.size': 7,
    'axes.linewidth': 0.75,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'pdf.fonttype': 42
})

# 2. 开始绘图 (尺寸调整为 2.25 x 1.8)
fig, ax1 = plt.subplots(figsize=(2.25, 1.8))

# --- 平滑处理函数 ---
x_raw = np.array([f * 100 for f in fractions])
x_smooth = np.linspace(x_raw.min(), x_raw.max(), 300)

def smooth_data(x, y):
    spl = make_interp_spline(x, y, k=3)
    return spl(x_smooth)

# 左轴绘制 R2 和 R
ax1.set_xlabel('Data Used (%)', fontsize=8)
ax1.set_ylabel('R² and R(ANN)', color='black', fontsize=8)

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
ax2.set_ylabel('MAE and RMSE(ANN)', color='black', fontsize=8)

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
ax1.legend(lines, labels, loc='best', fontsize=5, frameon=False, 
           framealpha=0.8, ncol=2, columnspacing=0.5, handlelength=1.5)

# 3. 保存结果 (1200 DPI TIFF)
plt.tight_layout(pad=0.2)
output_path_lc = r'Learning_Curve_Smoothed.tiff'
plt.savefig(output_path_lc, dpi=1200, bbox_inches='tight', 
            pil_kwargs={"compression": "tiff_lzw"})

print(f"符合ACS标准的平滑学习曲线已保存至: {output_path_lc}")
plt.show()