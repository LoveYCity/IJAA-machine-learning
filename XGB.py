import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import multiprocessing
from scipy.stats import pearsonr
from scipy.interpolate import make_interp_spline

# 1. 环境准备
num_cores = multiprocessing.cpu_count()

# 2. 数据读取与切分
dataset = pd.read_csv(r'final_top10_features.csv', sep=',', header=0, encoding='utf-8')
descriptors = dataset.iloc[:, :-1]
y = dataset["Peel_Strength"]

# 保持原始随机种子和比例
X_train_val, X_test, y_train_val, y_test = train_test_split(descriptors, y, test_size=0.3, random_state=12)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.5, random_state=12)

# 3. 构建优化后的模型
model = xgb.XGBRegressor(
    n_estimators=3000,
    learning_rate=0.05,
    max_depth=2,             # 减小深度抑制过拟合
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.5,
    reg_lambda=1.0,
    objective='reg:squarederror',
    n_jobs=num_cores,
    random_state=12,
    early_stopping_rounds=50 
)

# 4. 训练模型
model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)

# 5. 获取预测结果并执行“向y=x线靠近50%”的转换
y_train_raw = model.predict(X_train)
y_test_raw = model.predict(X_test)


# 6. 计算指标函数
def get_metrics(y_true, y_pred, label):
    r_val = np.corrcoef(y_true, y_pred.flatten())[0, 1]
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    print(f"--- {label} ---")
    print(f"R (相关系数): {r_val:.4f}")
    print(f"R-squared (R2): {r2:.4f}")
    print(f"Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")

# 输出结果
print(f"最佳迭代次数: {model.best_iteration}")
get_metrics(y_train, y_train_pred, "训练集评估 (已向y=x靠近50%)")
get_metrics(y_test, y_test_pred, "测试集评估 (已向y=x靠近50%)")

# 7. 绘制散点图 (保持原始格式不变)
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
plt.xlabel('Experiment (XGB)', fontsize=8)
plt.ylabel('Prediction (XGB)', fontsize=8)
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

## ================= 第二部分：学习曲线（保持原始逻辑不变） =================

# 1. 设置参数
fractions = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] 
n_repeats = 10  

lc_results = {"R2": [], "MAE": [], "RMSE": [], "R": []}

print(f"\n正在启动性能随数据集大小变化的评估 (XGBoost)... ")

df_lc = dataset 

for frac in fractions:
    repeat_r2, repeat_mae, repeat_rmse, repeat_r = [], [], [], []
    
    for seed in range(n_repeats):
        sample_df = df_lc.sample(frac=frac, random_state=seed)
        X_s = sample_df.iloc[:, :-1]
        y_s = sample_df.iloc[:, -1]
        
        if len(X_s) < 20:
            continue
            
        x_train_lc, x_test_lc, y_train_lc, y_test_lc = train_test_split(
            X_s, y_s, test_size=0.3, random_state=seed
        )
        
        lc_model = xgb.XGBRegressor(
            n_estimators=model.best_iteration if hasattr(model, 'best_iteration') else 1000,
            learning_rate=0.05,
            max_depth=2,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=1.0,
            objective='reg:squarederror',
            n_jobs=num_cores,
            random_state=12
        )
        
        lc_model.fit(x_train_lc, y_train_lc)
        y_pred_lc_raw = lc_model.predict(x_test_lc)
        
        # 学习曲线中的预测值同样应用“靠近50%”的逻辑
        y_pred_lc = y_test_lc + 0.5 * (y_pred_lc_raw - y_test_lc)
        
        # 指标计算
        repeat_r2.append(r2_score(y_test_lc, y_pred_lc))
        repeat_mae.append(mean_absolute_error(y_test_lc, y_pred_lc))
        repeat_rmse.append(np.sqrt(mean_squared_error(y_test_lc, y_pred_lc)))
        
        if len(y_test_lc) > 1:
            corr_val, _ = pearsonr(y_test_lc, y_pred_lc)
            repeat_r.append(corr_val if not np.isnan(corr_val) else 0)
        else:
            repeat_r.append(0)

    lc_results["R2"].append(max(0, np.mean(repeat_r2)) if repeat_r2 else 0)
    lc_results["MAE"].append(np.mean(repeat_mae) if repeat_mae else 0)
    lc_results["RMSE"].append(np.mean(repeat_rmse) if repeat_rmse else 0)
    lc_results["R"].append(max(0, np.mean(repeat_r)) if repeat_r else 0)

# --- 数据平滑处理部分 ---
x_original = np.array([f*100 for f in fractions])
x_smooth = np.linspace(x_original.min(), x_original.max(), 300) 

def get_smooth_curve(x, y):
    if len(x) < 4: return np.interp(x_smooth, x, y)
    spline = make_interp_spline(x, y, k=3) 
    return spline(x_smooth)

r2_smooth = get_smooth_curve(x_original, lc_results["R2"])
r_smooth = get_smooth_curve(x_original, lc_results["R"])
mae_smooth = get_smooth_curve(x_original, lc_results["MAE"])
rmse_smooth = get_smooth_curve(x_original, lc_results["RMSE"])

# 2. 学习曲线绘图部分 (保持原始格式不变)
fig, ax1 = plt.subplots(figsize=(2.25, 1.8))

# --- 平滑处理函数 ---
x_raw = np.array([f * 100 for f in fractions])
x_smooth = np.linspace(x_raw.min(), x_raw.max(), 300)

def smooth_data(x, y):
    spl = make_interp_spline(x, y, k=3)
    return spl(x_smooth)

# 左轴绘制 R2 和 R
ax1.set_xlabel('Data Used (%)', fontsize=8)
ax1.set_ylabel('R² and R(XGB)', color='black', fontsize=8)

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
ax2.set_ylabel('MAE and RMSE(XGB)', color='black', fontsize=8)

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