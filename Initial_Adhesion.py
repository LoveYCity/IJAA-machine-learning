import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from mordred import Calculator, descriptors
import os
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 已处理好的特征文件
processed_file = 'processed_features.csv'

if os.path.exists(processed_file):
    print(f"检测到文件 {processed_file}，直接读取...")
    features_df = pd.read_csv(processed_file)
else:
    # 初始化Mordred计算器，包括所有描述符
    calc = Calculator(descriptors, ignore_3D=False)
    
    # 读取数据
    df = pd.read_csv('Initial_Adhesion.csv')
    
    features = []
    targets = []
    
    # 遍历每一行数据
    for index, row in df.iterrows():
        try:
            # 初始化描述符总和为0
            total_descriptors = np.zeros(len(calc.descriptors))
            
            # 处理单体1-5
            for i in range(1, 6):
                smiles = row[f'Monomer{i}_SMILES']
                amount = row[f'Monomer{i}_Amount']
                if pd.notna(smiles) and str(smiles).strip() != '':
                    mol = Chem.MolFromSmiles(str(smiles))
                    if mol is not None:
                        # 生成3D构象
                        mol = Chem.AddHs(mol)
                        AllChem.EmbedMolecule(mol)
                        AllChem.MMFFOptimizeMolecule(mol)
                        # 计算描述符
                        desc = calc(mol)
                        desc_values = []
                        for d in desc.fill_missing():
                            try:
                                desc_values.append(float(d))
                            except:
                                desc_values.append(0.0)
                        # 乘以用量并累加
                        total_descriptors += np.array(desc_values) * amount
            
            # 处理引发剂
            init_smiles = row['Initiator_SMILES']
            init_amount = row['Initiator_Amount']
            if pd.notna(init_smiles) and str(init_smiles).strip() != '':
                mol = Chem.MolFromSmiles(str(init_smiles))
                if mol is not None:
                    mol = Chem.AddHs(mol)
                    AllChem.EmbedMolecule(mol)
                    AllChem.MMFFOptimizeMolecule(mol)
                    desc = calc(mol)
                    desc_values = []
                    for d in desc.fill_missing():
                        try:
                            desc_values.append(float(d))
                        except:
                            desc_values.append(0.0)
                    total_descriptors += np.array(desc_values) * init_amount
            
            # 添加交联剂特征
            cross_func = row['Crosslinker_Functional_Groups']
            cross_amount = row['Crosslinker_Amount']
            feature_vector = np.concatenate([total_descriptors, [cross_func, cross_amount]])
            
            features.append(feature_vector)
            targets.append(row['Initial_Adhesion'])
        except Exception as e:
            print(f"Error processing row {index}: {e}")
            continue
    
    # 创建特征列名
    feature_columns = [str(d) for d in calc.descriptors] + ['Crosslinker_Functional_Groups', 'Crosslinker_Amount']
    
    # 转换为DataFrame并保存
    features_df = pd.DataFrame(features, columns=feature_columns)
    features_df['Initial_Adhesion'] = targets
    features_df.to_csv('processed_features.csv', index=False)  #保存处理好的特征
    print(f"已生成并保存文件: {processed_file}")

# ================= 新增：排除特定描述符 =================
exclude_list = ['MAXsssGeH', 'MAXssssGe','MAXsAsH2','MAXssAsH','MAXsssAs','MAXsssdAs','MAXsssssAs','MAXsSeH','MAXdSe','MAXssSe',
 'MAXaaSe','MAXdssSe','MAXddssSe','MAXsBr','MAXsSnH3','MAXssSnH2','MAXsssSnH','MAXssssSn','MAXsI','MAXsPbH3','MAXssPbH2','MAXsssPbH','MAXssssPb',
 'MINdSe','MINssSe','MINaaSe','MINdssSe','MINddssSe','MINsBr','MINsSnH3','MINssSnH2','MINsssSnH','MINssssSn','MINsI','MINsPbH3','MINssPbH2','MINsssPbH',
 'MINssssPb','MINsLi','MINssBe','MINssssBe','MINssBH','MINsssB','MINssssB']
# 检查 DataFrame 中是否存在这些列，并将其删除
cols_to_drop = [c for c in exclude_list if c in features_df.columns]
if cols_to_drop:
    features_df = features_df.drop(columns=cols_to_drop)
    print(f"已手动排除描述符: {cols_to_drop}")
# =======================================================

# 删除全为0的列
features_df = features_df.loc[:, (features_df != 0).any(axis=0)]
print(f"当前特征数: {features_df.shape[1]}")

#删除y列包含空值的行
print("删除前Y列空值数量:", features_df['Initial_Adhesion'].isna().sum())
features_df = features_df.dropna(subset=['Initial_Adhesion'])
print("删除后Y列空值数量:", features_df['Initial_Adhesion'].isna().sum())

# 分离特征和目标变量
X = features_df.drop('Initial_Adhesion', axis=1)
y = features_df['Initial_Adhesion'].fillna(0)

# 使用SimpleImputer填充缺失值
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
X_imputed = imputer.fit_transform(X)

# 方差阈值过滤
var_selector = VarianceThreshold(threshold=0.01)
X_var = var_selector.fit_transform(X_imputed)

# 获取保留的特征索引
selected_indices = var_selector.get_support(indices=True)

# 获取保留的特征列名
remaining_cols = X.columns[selected_indices].tolist()

# 确保特征数量匹配
X_var_df = pd.DataFrame(X_var, columns=remaining_cols)
print(f"方差过滤后剩余特征数: {X_var_df.shape[1]}")

# 步骤2：随机森林特征重要性计算

# 训练随机森林模型
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_var_df, y)

# 获取特征重要性并排序
importance_df = pd.DataFrame({
    'feature': remaining_cols,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

def remove_high_correlation_features(df, importance_df, threshold=0.8):
    """
    根据特征重要性和相关系数去冗余
    策略：按重要性从高到低遍历，保留未被高相关覆盖的特征
    """
    # 按重要性排序特征列表
    sorted_features = importance_df['feature'].tolist()
    selected_features = []
    
    # 计算相关系数矩阵
    corr_matrix = df[sorted_features].corr().abs()
    
    # 遍历排序后的特征
    for feature in sorted_features:
        # 检查与已选特征的相关系数
        if len(selected_features) == 0:
            selected_features.append(feature)
        else:
            # 获取当前特征与已选特征的最大相关系数
            max_corr = corr_matrix.loc[feature, selected_features].max()
            if max_corr < threshold:
                selected_features.append(feature)
    return selected_features

# 设置相关系数阈值
CORR_THRESHOLD = 0.8
final_features = remove_high_correlation_features(X_var_df, importance_df, CORR_THRESHOLD)

# 构建最终数据集
X_final = X_var_df[final_features]
final_df = pd.concat([X_final, y], axis=1)
# 保存所有特征结果
final_df.to_csv('final_selected_features.csv', index=False)

top10_features = final_features[:10] if len(final_features) >= 10 else final_features

#构造重要性前10个特征
X_final_10 = X_var_df[top10_features]
final_df_10 = pd.concat([X_final_10, y], axis=1)

print(f"\n最终保留特征数: {X_final.shape[1]}")
top10_importance = importance_df[importance_df['feature'].isin(top10_features)]

top10_importance = top10_importance.set_index('feature').loc[top10_features].reset_index()

print("特征重要性Top10 (按去冗余后排序):")
print(top10_importance[['feature', 'importance']].to_string(index=False))

plt.figure(figsize=(10, 6))
plt.barh(top10_importance['feature'], top10_importance['importance'], color='#4682B4')
plt.xlabel('Importance Score', fontsize=12)
plt.ylabel('Features', fontsize=12)
plt.title('Top 10 Important Features (Tack)', fontsize=14)
plt.gca().invert_yaxis()  # 重要性从高到低显示
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('feature_importance_top10.png', dpi=300, bbox_inches='tight')
plt.show()

# 导出所有最终选中的特征重要性
final_importance_df = pd.DataFrame({'feature': final_features}).merge(importance_df, on='feature')
final_importance_df.to_csv('rf_feature_importance.csv', index=False)
# 保存最重要的10个特征
final_df_10.to_csv('final_top10_features.csv', index=False)