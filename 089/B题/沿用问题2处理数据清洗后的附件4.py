import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False 
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

# 1. 读取数据文件
file_path = r"./数据清洗后的附件4.xlsx"
raw_data = pd.read_excel(file_path, header=None, skiprows=1)
# 转换数据为数值类型，无法转换的设为NaN
def convert_to_float(x):
    try:
        return float(x)
    except:
        return np.nan

# 提取波长和反射率数据
wavelength_nm = raw_data.iloc[:, 0].apply(convert_to_float).dropna().values
reflectance = raw_data.iloc[:, 1].apply(convert_to_float).dropna().values

# 创建DataFrame方便后续处理
df = pd.DataFrame({
    'wavelength_nm': wavelength_nm,
    'reflectance': reflectance
})

print(f"数据读取完成，共{len(df)}个数据点")
print(f"波长范围: {df['wavelength_nm'].min():.1f} - {df['wavelength_nm'].max():.1f} nm")
print(f"反射率范围: {df['reflectance'].min():.2f} - {df['reflectance'].max():.2f} %")

# 2. 设置分析参数
# 入射角 (度)
theta_deg = 15.0

# 折射率模型参数 - 常数模型
n_value = 2.6      # 折射率常数值

# 折射率模型参数 - 柯西方程 (n(λ) = A + B/λ² + C/λ⁴)
# 其中λ单位为微米(μm)，A、B、C为柯西系数
cauchy_A = 2.58      # 柯西方程A系数
cauchy_B = 0.5     # 柯西方程B系数 (μm²)
# cauchy_C = 0.0001   # 柯西方程C系数 (μm⁴)

# 波长范围筛选 (nm)
lambda_min = 2500  # 最小波长
lambda_max = 25000 # 最大波长

# 峰识别参数
smooth_sigma = 3  # 高斯平滑的标准差
prominence = 0.01    # 峰的突出度阈值

# 误差参数
dlambda_nm = 1      # 波长不确定度 (nm)
dn = 0.02           # 折射率不确定度

# 3. 数据预处理和筛选
# 筛选波长范围
df_filtered = df[(df['wavelength_nm'] >= lambda_min) & (df['wavelength_nm'] <= lambda_max)].copy()

print(f"筛选后数据点数: {len(df_filtered)}")
print(f"筛选后波长范围: {df_filtered['wavelength_nm'].min():.1f} - {df_filtered['wavelength_nm'].max():.1f} nm")

# 提取筛选后的数据
wavelength_filtered = df_filtered['wavelength_nm'].values
reflectance_filtered = df_filtered['reflectance'].values

# 4. 检测极值点（峰）
# 高斯平滑预处理
reflectance_smoothed = gaussian_filter1d(reflectance_filtered, sigma=smooth_sigma)

# 检测峰
peak_indices, _ = find_peaks(reflectance_smoothed, prominence=prominence)

print(f"检测到 {len(peak_indices)} 个峰")

# 提取峰的波长和反射率
peak_wavelengths = wavelength_filtered[peak_indices]
peak_reflectances = reflectance_filtered[peak_indices]

# 按波长从大到小排序
sorted_indices = np.argsort(peak_wavelengths)[::-1]  # 降序排列
sorted_wavelengths = peak_wavelengths[sorted_indices]
sorted_reflectances = peak_reflectances[sorted_indices]

print("峰的波长 (从大到小):")
for i, wl in enumerate(sorted_wavelengths):
    print(f"峰{i+1}: {wl:.1f} nm, 反射率: {sorted_reflectances[i]:.2f}%")

# 5. 计算薄膜厚度
# 折射率计算函数（常数模型）
def calculate_refractive_index_constant(wavelength_m):
    """常数折射率模型"""
    return np.full_like(wavelength_m, n_value)

# 折射率计算函数（柯西方程模型）
def calculate_refractive_index(wavelength_m):
    """柯西方程折射率模型: n(λ) = A + B/λ² + C/λ⁴
    wavelength_m: 波长 (米)
    返回对应波长的折射率
    """
    # 将波长从米转换为微米 (1米 = 1e6微米)
    wavelength_um = wavelength_m * 1e6
    # 柯西方程计算折射率
    return cauchy_A + cauchy_B / (wavelength_um ** 2) # + cauchy_C / (wavelength_um ** 4)

# 厚度计算公式
def calculate_thickness(l1, l2, n1, n2, theta_deg):
    """
    根据两个相邻峰的波长计算外延层厚度
    l1, l2: 波长 (米)，l1 > l2
    n1, n2: 对应波长下的折射率
    theta_deg: 入射角 (度)
    """
    theta = np.deg2rad(theta_deg)  # 转换为弧度
    
    # 计算有效折射率的垂直分量
    term1 = np.sqrt(max(n2**2 - np.sin(theta)**2, 0.0)) / l2
    term2 = np.sqrt(max(n1**2 - np.sin(theta)**2, 0.0)) / l1
    denom = 2.0 * (term1 - term2)
    
    if abs(denom) < 1e-12:
        return np.nan
    
    return 1.0 / denom  # 干涉级次差为1

# 数值导数计算（中央差分法）
def numerical_derivative(func, x, delta):
    return (func(x + delta) - func(x - delta)) / (2.0 * delta)

# 计算每对相邻峰的厚度
thickness_results = []

for i in range(len(sorted_wavelengths) - 1):
    # 获取两个相邻峰的波长
    lambda1_nm = sorted_wavelengths[i]
    lambda2_nm = sorted_wavelengths[i + 1]
    
    # 转换为米
    lambda1_m = lambda1_nm * 1e-9
    lambda2_m = lambda2_nm * 1e-9
    
    # 计算折射率
    n1 = calculate_refractive_index(lambda1_m)
    n2 = calculate_refractive_index(lambda2_m)
    
    # 计算厚度
    thickness_m = calculate_thickness(lambda1_m, lambda2_m, n1, n2, theta_deg)
    
    # 计算不确定度
    if np.isfinite(thickness_m):
        # 波长不确定度 (米)
        dl1 = dlambda_nm * 1e-9
        dl2 = dlambda_nm * 1e-9
        
        # 选择导数步长
        eps_l1 = max(dl1 * 1e-2, 1e-12)
        eps_l2 = max(dl2 * 1e-2, 1e-12)
        eps_n1 = max(dn * 1e-2, 1e-6)
        eps_n2 = max(dn * 1e-2, 1e-6)
        
        # 计算各变量对厚度的偏导数
        dT_dl1 = numerical_derivative(
            lambda x: calculate_thickness(x, lambda2_m, n1, n2, theta_deg), 
            lambda1_m, eps_l1)
        
        dT_dl2 = numerical_derivative(
            lambda x: calculate_thickness(lambda1_m, x, n1, n2, theta_deg), 
            lambda2_m, eps_l2)
        
        dT_dn1 = numerical_derivative(
            lambda x: calculate_thickness(lambda1_m, lambda2_m, x, n2, theta_deg), 
            n1, eps_n1)
        
        dT_dn2 = numerical_derivative(
            lambda x: calculate_thickness(lambda1_m, lambda2_m, n1, x, theta_deg), 
            n2, eps_n2)
        
        # 误差传播公式
        var = (dT_dl1 * dl1)**2 + (dT_dl2 * dl2)** 2 + (dT_dn1 * dn)**2 + (dT_dn2 * dn)** 2
        sigma_m = np.sqrt(var)
        
        # 转换为微米
        thickness_um = thickness_m * 1e6
        sigma_um = sigma_m * 1e6
        
        # 筛选合理的厚度值 (0 < T < 10微米)
        if thickness_um > 0 and thickness_um < 10:
            thickness_results.append({
                'pair_index': i + 1,
                'lambda1_nm': lambda1_nm,
                'lambda2_nm': lambda2_nm,
                'n1': float(n1),
                'n2': float(n2),
                'thickness_um': thickness_um,
                'sigma_um': sigma_um
            })

# 创建结果DataFrame
results_df = pd.DataFrame(thickness_results)

if not results_df.empty:
    print("\n厚度计算结果:")
    print(results_df[['pair_index', 'lambda1_nm', 'lambda2_nm', 'thickness_um', 'sigma_um']].round(4))
    
    # 计算统计结果
    thickness_values = results_df['thickness_um'].values
    sigma_values = results_df['sigma_um'].values
    
    # 简单平均和标准差
    mean_thickness = np.mean(thickness_values)
    std_thickness = np.std(thickness_values, ddof=1) if len(thickness_values) > 1 else 0
    
    # 加权平均 (权重 = 1/σ²)
    valid = sigma_values > 0
    if valid.sum() > 0:
        weights = 1.0 / (sigma_values[valid]**2)
        weighted_mean = np.sum(weights * thickness_values[valid]) / np.sum(weights)
        weighted_sigma = np.sqrt(1.0 / np.sum(weights))
    else:
        weighted_mean = mean_thickness
        weighted_sigma = std_thickness / np.sqrt(len(thickness_values)) if len(thickness_values) > 0 else 0
    
    print(f"\n统计结果:")
    print(f"简单平均厚度: {mean_thickness:.3f} ± {std_thickness:.3f} μm")
    print(f"加权平均厚度: {weighted_mean:.3f} ± {weighted_sigma:.3f} μm")
    print(f"数据点数量: {len(thickness_values)}")
    
    # 6. 可靠性分析
    print("\n===== 可靠性分析 =====")
    
    # 6.1 一致性分析
    # 计算变异系数 (CV)
    cv = std_thickness / mean_thickness * 100 if mean_thickness > 0 else 0
    print(f"变异系数 (CV): {cv:.2f}%")
    
    # 判断一致性等级
    if cv < 5:
        cv_rating = "优秀"
    elif cv < 10:
        cv_rating = "良好"
    elif cv < 20:
        cv_rating = "一般"
    else:
        cv_rating = "较差"
    print(f"结果一致性: {cv_rating} (CV < 10% 为可接受)")
    
    # 6.2 异常值检测 (使用Z-score方法)
    z_scores = np.abs(stats.zscore(thickness_values))
    threshold = 3  # 3σ原则
    outliers = np.where(z_scores > threshold)[0]
    
    print(f"\n异常值检测 (Z-score > {threshold}):")
    if len(outliers) > 0:
        print(f"检测到 {len(outliers)} 个异常值: {outliers + 1} (峰对序号)")
        # 移除异常值后的统计
        filtered_values = np.delete(thickness_values, outliers)
        filtered_mean = np.mean(filtered_values)
        filtered_std = np.std(filtered_values, ddof=1) if len(filtered_values) > 1 else 0
        print(f"移除异常值后的平均值: {filtered_mean:.3f} ± {filtered_std:.3f} μm")
    else:
        print("未检测到异常值")
    
    # # 6.3 结果分布分析
    # # 正态性检验
    # stat, p_value = stats.shapiro(thickness_values)
    # normality = "符合" if p_value > 0.05 else "不符合"
    # print(f"\n正态性检验 (Shapiro-Wilk): p值 = {p_value:.4f}, {normality}正态分布")
    
    # # 6.4 峰参数敏感性分析
    # # 分析厚度与峰间距的关系
    # peak_spacing = results_df['lambda1_nm'] - results_df['lambda2_nm']
    # correlation, p_corr = stats.pearsonr(peak_spacing, results_df['thickness_um'])
    # print(f"\n厚度与峰间距相关性: r = {correlation:.4f}, p = {p_corr:.4f}")
    
    # 7. 保存结果到Excel
    results_df.to_excel('数据清洗后的附件4求得的外延层厚度.xlsx', index=False)
    print(f"\n结果已保存到: 数据清洗后的附件4求得的外延层厚度.xlsx")
else:
    print("\n未找到有效的厚度计算结果")

# 8. 数据可视化 - 分开绘制三张图

# 图表1: 光谱图与峰标记
plt.figure(figsize=(12, 8))
plt.plot(df_filtered['wavelength_nm'], df_filtered['reflectance'], 
         color='blue', label='反射光谱')
plt.scatter(peak_wavelengths, peak_reflectances, 
            color='red', marker='x', s=60, label='检测到的峰')

plt.xlabel('波长 (nm)')
plt.ylabel('反射率 (%)')
plt.title(f'反射光谱与峰检测 (θ={theta_deg}°)')
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()

# 图表2: 厚度计算结果
plt.figure(figsize=(12, 8))
if not results_df.empty:
    # 绘制每个数据点的厚度及其误差棒
    x = np.arange(len(results_df))
    plt.errorbar(x, results_df['thickness_um'], yerr=results_df['sigma_um'],
                 fmt='o', capsize=5, color='blue', label='各对峰计算的厚度')
    
    # 添加折射率标注 (n1和n2)
    for i in range(len(results_df)):
        # 获取当前峰对的折射率值
        n1 = results_df.iloc[i]['n1']
        n2 = results_df.iloc[i]['n2']
        # 在数据点上方添加文本标注，显示n1和n2
        plt.text(
            x[i],  # x坐标
            results_df['thickness_um'].iloc[i] + results_df['sigma_um'].iloc[i] + 0.1,  # y坐标（误差棒上方偏移）
            f'n1: {n1:.3f}\nn2: {n2:.3f}',  # 显示文本（保留3位小数）
            fontsize=8,  # 字体大小
            ha='center',  # 水平居中对齐
            va='bottom',  # 垂直底部对齐
            bbox=dict(facecolor='white', alpha=0.7, boxstyle='round,pad=0.3')  # 白色半透明背景框
        )
    
    # 添加平均值线
    plt.axhline(y=mean_thickness, color='red', linestyle='--', 
                label=f'简单平均: {mean_thickness:.3f} μm')
    plt.axhline(y=weighted_mean, color='green', linestyle='-.',
                label=f'加权平均: {weighted_mean:.3f} μm')
    
    plt.xlabel('峰对序号')
    plt.ylabel('厚度 (μm)')
    plt.title('外延层厚度计算结果 (含折射率标注)')  # 更新标题
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
else:
    plt.text(0.5, 0.5, '未检测到有效的峰对进行厚度计算', 
             horizontalalignment='center', verticalalignment='center',
             transform=plt.gca().transAxes, fontsize=12)
    plt.axis('off')
plt.tight_layout()
plt.show()

# 图表3: 可靠性分析可视化
plt.figure(figsize=(12, 8))
if not results_df.empty:
    # 绘制厚度分布直方图
    plt.hist(thickness_values, bins=10, alpha=0.7, color='blue', edgecolor='black')
    plt.axvline(mean_thickness, color='red', linestyle='--', 
                label=f'平均值: {mean_thickness:.3f} μm')
    plt.axvspan(mean_thickness - std_thickness, mean_thickness + std_thickness, 
                color='red', alpha=0.2, label=f'±1σ: {std_thickness:.3f} μm')
    
    plt.xlabel('厚度 (μm)')
    plt.ylabel('频率')
    plt.title(f'厚度分布 (CV={cv:.2f}%)')
    plt.grid(True, linestyle='--', alpha=0.7, axis='y')
    plt.legend()
else:
    plt.text(0.5, 0.5, '无数据进行可靠性分析', 
             horizontalalignment='center', verticalalignment='center',
             transform=plt.gca().transAxes, fontsize=12)
    plt.axis('off')
plt.tight_layout()
plt.show()

print("\n分析完成！")