import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor 
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score,make_scorer
from sklearn.model_selection import cross_val_score,KFold,StratifiedKFold,LeavePOut,LeaveOneOut,ShuffleSplit
from sklearn.model_selection import GridSearchCV
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_predict
from sklearn import metrics
import math
from matplotlib.pyplot import MultipleLocator
import seaborn as sns


r2_scorer = make_scorer(r2_score)


dataset = pd.read_csv(r'final_top10_features.csv', sep=',',header=0,encoding='utf-8')

descriptors = dataset.iloc[:,:-1] 
y = dataset["Peel_Strength"] 


X_train, X_test, y_train, y_test = train_test_split(descriptors, y, test_size=0.3, random_state=12)


#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
superpa1 = []
superpa2 = []
superpa_index = []
score = []

l_min = 20
l_max = 1000
l_step = 100

for i in np.arange(l_min, l_max, l_step):
    RFR_ = RandomForestRegressor(
        n_estimators=i,          # 增加树的数量
        random_state=42,         # 固定随机种子
        max_depth=10,            # 增加树的深度
        min_samples_split=5,     # 增加最小样本分裂数
        min_samples_leaf=2,      # 增加叶子节点的最小样本数
        max_features="sqrt",     # 使用平方根数量的特征
        bootstrap=True,          # 启用 bootstrap
        oob_score=True           # 启用袋外样本评估
                                )#

    score = cross_val_score(RFR_,descriptors, y, scoring='r2', cv=5)
    score = score.mean()  
    np.append(score,score)    
    RFR_ =  RFR_.fit(X_train, y_train)

    y_train_pred = RFR_.predict(X_train)
    y_test_pred = RFR_.predict(X_test)


    y_total = RFR_.predict(descriptors)
    print(y_total)
    print(max(y_total))
    maxindex  = np.argmax(y_total)
    print(maxindex)
    print(descriptors.iloc[maxindex,:])

    score_test = RFR_.score(X_test,y_test)

    print('R-squared (R2):', score_test)

    #######################################################

    mse = mean_squared_error(y_train, y_train_pred)
    mae = mean_absolute_error(y_train, y_train_pred)
    r2 = r2_score(y_train, y_train_pred)

    correlation_matrix = np.corrcoef(y_train,y_train_pred)
    correlation_coefficient = correlation_matrix[0, 1]



    RFR = RandomForestRegressor(n_estimators=80,n_jobs=-1,random_state=42)
    score = cross_val_score(RFR,X_train, y_train, scoring='r2', cv=5)
    score = score.mean()
    print("cross_val_score:{}".format(score))


    print("训练集：")
    print('Mean Squared Error (RMSE):', math.sqrt(mse))
    print('Mean Absolute Error (MAE):', mae)
    print('R-squared (R2):', r2)
    print("相关系数(R):", correlation_coefficient)
    superpa1.append(r2)

        #######################################################

    print("测试集：")
    mse = mean_squared_error(y_test, y_test_pred)
    mae = mean_absolute_error(y_test, y_test_pred)
    r2 = r2_score(y_test, y_test_pred)
    correlation_matrix = np.corrcoef(y_test,y_test_pred)
    correlation_coefficient = correlation_matrix[0, 1]

    print('Mean Squared Error (RMSE):', math.sqrt(mse))
    print('Mean Absolute Error (MAE):', mae)
    print('R-squared (R2):', r2)
    print("相关系数(R):", correlation_coefficient)
    superpa2.append(r2)
    superpa_index.append(i)

# print("r2:{}".format(max(superpa2)))
# Index = superpa2.index(max(superpa2))
# print("i:{}".format(superpa_index[Index]))


plt.figure(figsize=[15,10])
plt.plot(np.arange(l_min,l_max,l_step),superpa1,c='red', label='train')
plt.plot(np.arange(l_min,l_max,l_step),superpa2,c='blue', label='test')
plt.xticks(np.arange(l_min,l_max,l_step))
plt.yticks(np.linspace(0,1,50))

plt.savefig(r'C:\\Users\\DELL\\Desktop\\ML\\No2\\Peel_Strength\\model_performance\\RandomForest\\R2.jpg')
plt.show()

# ==========================================
# 此处保留原热图
# ==========================================
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

plt.figure(figsize=(3.4, 2.8))
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False

corr = descriptors.corr()
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
fig_ax = sns.heatmap(corr, mask=mask, xticklabels=corr.columns, yticklabels=corr.columns,
                     cmap='coolwarm', center=0, vmin=-1, vmax=1, annot=False, 
                     linewidths=0.75, linecolor='black', cbar_kws={"shrink": 1.0, "pad": 0.02})

plt.xticks(fontsize=8, rotation=45, ha='right')
plt.yticks(fontsize=8)
plt.tick_params(width=0.75, length=3)

# 增强坐标轴和边框显示
ax = plt.gca()
ax.spines['top'].set_visible(True)
ax.spines['right'].set_visible(True)
ax.spines['bottom'].set_visible(True)
ax.spines['left'].set_visible(True)
ax.spines['top'].set_linewidth(0.75)
ax.spines['right'].set_linewidth(0.75)
ax.spines['bottom'].set_linewidth(0.75)
ax.spines['left'].set_linewidth(0.75)

# 调整颜色棒样式与SHAP图一致
cbar = ax.collections[0].colorbar
cbar.outline.set_linewidth(0.5)
# 设置颜色棒刻度和标签
cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
cbar.set_ticklabels(['-1', '-0.5', '0', '0.5', '1'])
output_path_heat = r'heatmap_Peel_Strength.tiff'
plt.savefig(output_path_heat, dpi=1200, bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})
plt.show()

# ==========================================
# 核心修改：SHAP 值分析部分 (ACS AMI 标准)
# ==========================================
import shap
import matplotlib.pyplot as plt
import numpy as np

# 1. 基础配置：ACS 推荐 Arial 字体，最小线宽 0.5pt
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.grid'] = False

explainer = shap.Explainer(RFR_)
shap_values = explainer(descriptors)


# --- B. 蜜蜂群图 Beeswarm Plot (符合单栏 3.33 inch 宽度) ---
# ACS 建议复杂图表可以稍微宽一点，这里设为 4 inch 以保证文字不重叠
plt.figure(figsize=(3.4, 2.8))
shap.plots.beeswarm(shap_values, max_display=10, show=False, color_bar=False)
# 调整轴标签和刻度
ax_bee = plt.gca()
ax_bee.set_xlim(-5, 5)
ax_bee.set_xticks([-5,-4,-3, -2,-1, 0,1, 2,3, 4,5])
font_props = {
    'fontfamily': 'Arial',
    'fontsize': 10,
    'fontweight': 'normal', # 显式指定 normal，防止 SHAP 默认加粗
    'color': 'black'
}
# 强制刷新 Y 轴标签 (特征名)
for label in ax_bee.get_yticklabels():
    label.update(font_props)

# 强制刷新 X 轴标签 (数值)
for label in ax_bee.get_xticklabels():
    label.update(font_props)
    ax_bee.set_xlabel('SHAP value (impact on model output)', fontfamily='Arial', fontsize=10)

# 移除刻度线的细微差异
ax_bee.tick_params(axis='both', which='both', direction='in', width=0.5, length=3)
# 修正配色方案并添加 Colorbar
m = plt.cm.ScalarMappable(cmap=plt.get_cmap("coolwarm"))
cb = plt.colorbar(m, ax=ax_bee,pad=0.02)
cb.set_label("Feature value", size=10)
cb.ax.tick_params(labelsize=8, width=0.5)
cb.outline.set_linewidth(0.5)
cb.set_ticks([0, 1])
cb.set_ticklabels(['Low', 'High'])
plt.tight_layout()
output_path_bee = r'shap_Peel_Strength.tiff'
plt.savefig(output_path_bee, dpi=1200, bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})
plt.show()
print(f"Beeswarm plot saved to {output_path_bee}")


# ==========================================
# 后续代码保持原样
# ==========================================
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
plt.xlabel('Experiment (RF)', fontsize=8)
plt.ylabel('Prediction (RF)', fontsize=8)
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

# 后续学习曲线代码（略，保持您提供的原文逻辑...）
# [此处接您提供的原始学习曲线评估和绘图代码，不做任何改动]

# ==========================================================
# 以下为新增代码：模型性能随数据集大小变化的曲线图 (Y轴从0开始)
# ==========================================================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor # 补全缺失的导入
from scipy.interpolate import make_interp_spline # 用于生成平滑曲线

# 1. 设置参数
fractions = [ 0.1, 0.2,0.3, 0.4, 0.5,0.6,0.7, 0.8, 0.9,1.0] # 数据集比例
n_repeats = 10  # 10次取平均

# 存储结果
lc_results = {
    "R2": [],
    "MAE": [],
    "RMSE": [],
    "R": []
}

print("\n正在启动性能随数据集大小变化的评估...")

for frac in fractions:
    repeat_r2, repeat_mae, repeat_rmse, repeat_r = [], [], [], []
    
    for seed in range(n_repeats):
        # 按照比例随机采样
        sample_df = dataset.sample(frac=frac, random_state=seed)
        X_s = sample_df.iloc[:, :-1]
        y_s = sample_df.iloc[:, -1]
        
        # 样本量过小时跳过
        if len(X_s) < 10:
            continue
            
        x_train_lc, x_test_lc, y_train_lc, y_test_lc = train_test_split(
            X_s, y_s, test_size=0.3, random_state=seed
        )
        
        lc_model = RandomForestRegressor(
            n_estimators=100, 
            random_state=42, 
            max_depth=10, 
            max_features="sqrt"
        )
        lc_model.fit(x_train_lc, y_train_lc)
        y_pred_lc = lc_model.predict(x_test_lc)
        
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
    lc_results["R"].append(np.mean(repeat_r))

# 2. 开始绘图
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
ax1.set_ylabel('R² and R(RF)', color='black', fontsize=8)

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
ax2.set_ylabel('MAE and RMSE(RF)', color='black', fontsize=8)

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