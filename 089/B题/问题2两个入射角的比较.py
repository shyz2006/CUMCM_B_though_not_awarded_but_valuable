import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# 分析参数设置
# 替换原n_value为柯西方程系数（A, B, C）
cauchy_A = 2.58          # 柯西方程A系数
cauchy_B = 0.5         # 柯西方程B系数 (μm²)
# cauchy_C = 100.0        # 柯西方程C系数 (μm⁴)
lambda_min = 2000
lambda_max = 25000
smooth_sigma = 3
prominence = 0.01
dlambda_nm = 1.0
dn = 0.02

# 定义文件路径和标签
file1 = r"./数据清洗后的附件1.xlsx"
label1 = "数据清洗后的附件1"
file2 = r"./数据清洗后的附件2.xlsx"
label2 = "数据清洗后的附件2"

# 数据处理和分析函数
def convert_to_float(x):
    """转换为浮点数，失败则返回NaN"""
    try:
        return float(x)
    except:
        return np.nan

def calculate_refractive_index(wavelength_m):
    """柯西方程折射率模型 n(λ) = A + B/λ² + C/λ⁴，λ单位：μm"""
    # 将波长从米转换为微米 (1米 = 1e6微米)
    lambda_um = wavelength_m * 1e6
    # 计算柯西方程各项
    n = cauchy_A + cauchy_B / (lambda_um ** 2) # + cauchy_C / (lambda_um ** 4)
    return n

def calculate_thickness(l1, l2, n1, n2, theta_deg):
    """根据两个相邻峰的波长计算薄膜厚度"""
    theta = np.deg2rad(theta_deg)  # 转换为弧度
    
    # 计算有效折射率的垂直分量
    term1 = np.sqrt(max(n2**2 - np.sin(theta)**2, 0.0)) / l2
    term2 = np.sqrt(max(n1**2 - np.sin(theta)**2, 0.0)) / l1
    denom = 2.0 * (term1 - term2)
    
    if abs(denom) < 1e-12:
        return np.nan
    
    return 1.0 / denom  # 干涉级次差为1

def numerical_derivative(func, x, delta):
    """数值导数计算（中央差分法）"""
    return (func(x + delta) - func(x - delta)) / (2.0 * delta)

# 处理第一个文件
# 读取数据
raw_data1 = pd.read_excel(file1, header=None, skiprows=1)
wavelength_nm1 = raw_data1.iloc[:, 0].apply(convert_to_float).dropna().values
reflectance1 = raw_data1.iloc[:, 1].apply(convert_to_float).dropna().values

df1 = pd.DataFrame({
    'wavelength_nm': wavelength_nm1,
    'reflectance': reflectance1
})

print(f"数据读取完成，共{len(df1)}个数据点")
print(f"波长范围: {df1['wavelength_nm'].min():.1f} - {df1['wavelength_nm'].max():.1f} nm")
print(f"反射率范围: {df1['reflectance'].min():.2f} - {df1['reflectance'].max():.2f} %")

# 数据筛选
df_filtered1 = df1[(df1['wavelength_nm'] >= lambda_min) & (df1['wavelength_nm'] <= lambda_max)].copy()

print(f"筛选后数据点数: {len(df_filtered1)}")
print(f"筛选后波长范围: {df_filtered1['wavelength_nm'].min():.1f} - {df_filtered1['wavelength_nm'].max():.1f} nm")

wavelength_filtered1 = df_filtered1['wavelength_nm'].values
reflectance_filtered1 = df_filtered1['reflectance'].values

# 检测峰
reflectance_smoothed1 = gaussian_filter1d(reflectance_filtered1, sigma=smooth_sigma)
peak_indices1, _ = find_peaks(reflectance_smoothed1, prominence=prominence)

print(f"检测到 {len(peak_indices1)} 个峰")

# 提取峰数据
peak_wavelengths1 = wavelength_filtered1[peak_indices1]
peak_reflectances1 = reflectance_filtered1[peak_indices1]

# 排序峰
sorted_indices1 = np.argsort(peak_wavelengths1)[::-1]
sorted_wavelengths1 = peak_wavelengths1[sorted_indices1]
sorted_reflectances1 = peak_reflectances1[sorted_indices1]

print("峰的波长 (从大到小):")
for i, wl in enumerate(sorted_wavelengths1):
    print(f"峰{i+1}: {wl:.1f} nm, 反射率: {sorted_reflectances1[i]:.2f}%")

# 计算厚度
thickness_results1 = []

for i in range(len(sorted_wavelengths1) - 1):
    lambda1_nm = sorted_wavelengths1[i]
    lambda2_nm = sorted_wavelengths1[i + 1]
    
    lambda1_m = lambda1_nm * 1e-9
    lambda2_m = lambda2_nm * 1e-9
    
    n1 = calculate_refractive_index(lambda1_m)
    n2 = calculate_refractive_index(lambda2_m)
    
    thickness_m = calculate_thickness(lambda1_m, lambda2_m, n1, n2, theta_deg=10.0)
    
    if np.isfinite(thickness_m):
        dl1 = dlambda_nm * 1e-9
        dl2 = dlambda_nm * 1e-9
        
        eps_l1 = max(dl1 * 1e-2, 1e-12)
        eps_l2 = max(dl2 * 1e-2, 1e-12)
        eps_n1 = max(dn * 1e-2, 1e-6)
        eps_n2 = max(dn * 1e-2, 1e-6)
        
        dT_dl1 = numerical_derivative(
            lambda x: calculate_thickness(x, lambda2_m, n1, n2, theta_deg=10.0), lambda1_m, eps_l1)
        
        dT_dl2 = numerical_derivative(
            lambda x: calculate_thickness(lambda1_m, x, n1, n2, theta_deg=10.0), lambda2_m, eps_l2)
        
        dT_dn1 = numerical_derivative(
            lambda x: calculate_thickness(lambda1_m, lambda2_m, x, n2, theta_deg=10.0), n1, eps_n1)
        
        dT_dn2 = numerical_derivative(
            lambda x: calculate_thickness(lambda1_m, lambda2_m, n1, x, theta_deg=10.0), n2, eps_n2)
        
        var = (dT_dl1 * dl1)**2 + (dT_dl2 * dl2)** 2 + (dT_dn1 * dn)**2 + (dT_dn2 * dn)** 2
        sigma_m = np.sqrt(var)
        
        thickness_um = thickness_m * 1e6
        sigma_um = sigma_m * 1e6
        
        if thickness_um > 0 and thickness_um < 10:
            thickness_results1.append({
                'pair_index': i + 1,
                'lambda1_nm': lambda1_nm,
                'lambda2_nm': lambda2_nm,
                'n1': float(n1),
                'n2': float(n2),
                'thickness_um': thickness_um,
                'sigma_um': sigma_um
            })

results_df1 = pd.DataFrame(thickness_results1)

if not results_df1.empty:
    print(f"\n厚度计算结果:")
    print(results_df1[['pair_index', 'lambda1_nm', 'lambda2_nm', 'thickness_um', 'sigma_um']].round(4))
    
    thickness_values1 = results_df1['thickness_um'].values
    sigma_values1 = results_df1['sigma_um'].values
    
    mean_thickness1 = np.mean(thickness_values1)
    std_thickness1 = np.std(thickness_values1, ddof=1) if len(thickness_values1) > 1 else 0
    
    valid1 = sigma_values1 > 0
    if valid1.sum() > 0:
        weights1 = 1.0 / (sigma_values1[valid1]**2)
        weighted_mean1 = np.sum(weights1 * thickness_values1[valid1]) / np.sum(weights1)
        weighted_sigma1 = np.sqrt(1.0 / np.sum(weights1))
    else:
        weighted_mean1 = mean_thickness1
        weighted_sigma1 = std_thickness1 / np.sqrt(len(thickness_values1)) if len(thickness_values1) > 0 else 0
    
    print(f"\n统计结果:")
    print(f"简单平均厚度: {mean_thickness1:.3f} ± {std_thickness1:.3f} μm")
    print(f"加权平均厚度: {weighted_mean1:.3f} ± {weighted_sigma1:.3f} μm")
    print(f"数据点数量: {len(thickness_values1)}")
    
    output_file1 = f'薄膜厚度计算结果_{label1}.xlsx'
    results_df1.to_excel(output_file1, index=False)
    print(f"\n结果已保存到: {output_file1}")
else:
    print("\n未找到有效的厚度计算结果")
    mean_thickness1 = np.nan
    std_thickness1 = np.nan
    weighted_mean1 = np.nan
    weighted_sigma1 = np.nan

# 处理第二个文件
# 读取数据
raw_data2 = pd.read_excel(file2, header=None, skiprows=1)
wavelength_nm2 = raw_data2.iloc[:, 0].apply(convert_to_float).dropna().values
reflectance2 = raw_data2.iloc[:, 1].apply(convert_to_float).dropna().values

df2 = pd.DataFrame({
    'wavelength_nm': wavelength_nm2,
    'reflectance': reflectance2
})

print(f"数据读取完成，共{len(df2)}个数据点")
print(f"波长范围: {df2['wavelength_nm'].min():.1f} - {df2['wavelength_nm'].max():.1f} nm")
print(f"反射率范围: {df2['reflectance'].min():.2f} - {df2['reflectance'].max():.2f} %")

# 数据筛选
df_filtered2 = df2[(df2['wavelength_nm'] >= lambda_min) & (df2['wavelength_nm'] <= lambda_max)].copy()

print(f"筛选后数据点数: {len(df_filtered2)}")
print(f"筛选后波长范围: {df_filtered2['wavelength_nm'].min():.1f} - {df_filtered2['wavelength_nm'].max():.1f} nm")

wavelength_filtered2 = df_filtered2['wavelength_nm'].values
reflectance_filtered2 = df_filtered2['reflectance'].values

# 检测峰
reflectance_smoothed2 = gaussian_filter1d(reflectance_filtered2, sigma=smooth_sigma)
peak_indices2, _ = find_peaks(reflectance_smoothed2, prominence=prominence)

print(f"检测到 {len(peak_indices2)} 个峰")

# 提取峰数据
peak_wavelengths2 = wavelength_filtered2[peak_indices2]
peak_reflectances2 = reflectance_filtered2[peak_indices2]

# 排序峰
sorted_indices2 = np.argsort(peak_wavelengths2)[::-1]
sorted_wavelengths2 = peak_wavelengths2[sorted_indices2]
sorted_reflectances2 = peak_reflectances2[sorted_indices2]

print("峰的波长 (从大到小):")
for i, wl in enumerate(sorted_wavelengths2):
    print(f"峰{i+1}: {wl:.1f} nm, 反射率: {sorted_reflectances2[i]:.2f}%")

# 计算厚度
thickness_results2 = []

for i in range(len(sorted_wavelengths2) - 1):
    lambda1_nm = sorted_wavelengths2[i]
    lambda2_nm = sorted_wavelengths2[i + 1]
    
    lambda1_m = lambda1_nm * 1e-9
    lambda2_m = lambda2_nm * 1e-9
    
    n1 = calculate_refractive_index(lambda1_m)
    n2 = calculate_refractive_index(lambda2_m)
    
    thickness_m = calculate_thickness(lambda1_m, lambda2_m, n1, n2, theta_deg=15.0)
    
    if np.isfinite(thickness_m):
        dl1 = dlambda_nm * 1e-9
        dl2 = dlambda_nm * 1e-9
        
        eps_l1 = max(dl1 * 1e-2, 1e-12)
        eps_l2 = max(dl2 * 1e-2, 1e-12)
        eps_n1 = max(dn * 1e-2, 1e-6)
        eps_n2 = max(dn * 1e-2, 1e-6)
        
        dT_dl1 = numerical_derivative(
            lambda x: calculate_thickness(x, lambda2_m, n1, n2, theta_deg=15.0), lambda1_m, eps_l1)
        
        dT_dl2 = numerical_derivative(
            lambda x: calculate_thickness(lambda1_m, x, n1, n2, theta_deg=15.0), lambda2_m, eps_l2)
        
        dT_dn1 = numerical_derivative(
            lambda x: calculate_thickness(lambda1_m, lambda2_m, x, n2, theta_deg=15.0), n1, eps_n1)
        
        dT_dn2 = numerical_derivative(
            lambda x: calculate_thickness(lambda1_m, lambda2_m, n1, x, theta_deg=15.0), n2, eps_n2)
        
        var = (dT_dl1 * dl1)**2 + (dT_dl2 * dl2)** 2 + (dT_dn1 * dn)**2 + (dT_dn2 * dn)** 2
        sigma_m = np.sqrt(var)
        
        thickness_um = thickness_m * 1e6
        sigma_um = sigma_m * 1e6
        
        if thickness_um > 0 and thickness_um < 10:
            thickness_results2.append({
                'pair_index': i + 1,
                'lambda1_nm': lambda1_nm,
                'lambda2_nm': lambda2_nm,
                'n1': float(n1),
                'n2': float(n2),
                'thickness_um': thickness_um,
                'sigma_um': sigma_um
            })

results_df2 = pd.DataFrame(thickness_results2)

if not results_df2.empty:
    print(f"\n厚度计算结果:")
    print(results_df2[['pair_index', 'lambda1_nm', 'lambda2_nm', 'thickness_um', 'sigma_um']].round(4))
    
    thickness_values2 = results_df2['thickness_um'].values
    sigma_values2 = results_df2['sigma_um'].values
    
    mean_thickness2 = np.mean(thickness_values2)
    std_thickness2 = np.std(thickness_values2, ddof=1) if len(thickness_values2) > 1 else 0
    
    valid2 = sigma_values2 > 0
    if valid2.sum() > 0:
        weights2 = 1.0 / (sigma_values2[valid2]**2)
        weighted_mean2 = np.sum(weights2 * thickness_values2[valid2]) / np.sum(weights2)
        weighted_sigma2 = np.sqrt(1.0 / np.sum(weights2))
    else:
        weighted_mean2 = mean_thickness2
        weighted_sigma2 = std_thickness2 / np.sqrt(len(thickness_values2)) if len(thickness_values2) > 0 else 0
    
    print(f"\n统计结果:")
    print(f"简单平均厚度: {mean_thickness2:.3f} ± {std_thickness2:.3f} μm")
    print(f"加权平均厚度: {weighted_mean2:.3f} ± {weighted_sigma2:.3f} μm")
    print(f"数据点数量: {len(thickness_values2)}")
    
    output_file2 = f'外延层厚度计算结果_{label2}.xlsx'
    results_df2.to_excel(output_file2, index=False)
    print(f"\n结果已保存到: {output_file2}")
else:
    print("\n未找到有效的厚度计算结果")
    mean_thickness2 = np.nan
    std_thickness2 = np.nan
    weighted_mean2 = np.nan
    weighted_sigma2 = np.nan

# 生成对比图表 - 光谱对比
plt.figure(figsize=(12, 6))
plt.plot(df_filtered1['wavelength_nm'], df_filtered1['reflectance'], 
         color='blue', label=label1)
plt.scatter(peak_wavelengths1, peak_reflectances1, 
            color='red', marker='x', s=60, label=f'{label1} 峰')

plt.plot(df_filtered2['wavelength_nm'], df_filtered2['reflectance'], 
         color='green', label=label2)
plt.scatter(peak_wavelengths2, peak_reflectances2, 
            color='orange', marker='o', s=60, label=f'{label2} 峰')

plt.xlabel('波长 (nm)')
plt.ylabel('反射率 (%)')
plt.title('反射光谱对比')
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()

# 生成对比图表 - 厚度计算结果对比
plt.figure(figsize=(12, 6))

has_results1 = not results_df1.empty
has_results2 = not results_df2.empty

if has_results1 and has_results2:
    x1 = np.arange(len(results_df1))
    plt.errorbar(x1, results_df1['thickness_um'], 
                 yerr=results_df1['sigma_um'],
                 fmt='o', capsize=5, color='blue', 
                 label=f'{label1} 厚度')
    
    x2 = np.arange(len(results_df2)) + len(results_df1) + 1
    plt.errorbar(x2, results_df2['thickness_um'], 
                 yerr=results_df2['sigma_um'],
                 fmt='s', capsize=5, color='green', 
                 label=f'{label2} 厚度')
    
    if np.isfinite(mean_thickness1):
        plt.axhline(y=mean_thickness1, color='blue', linestyle='--', 
                   label=f'{label1} 平均: {mean_thickness1:.3f} μm')
    
    if np.isfinite(mean_thickness2):
        plt.axhline(y=mean_thickness2, color='green', linestyle='--', 
                   label=f'{label2} 平均: {mean_thickness2:.3f} μm')
    
    plt.xlabel('峰对序号')
    plt.ylabel('厚度 (μm)')
    plt.title('外延层厚度计算结果对比')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
else:
    message = []
    if not has_results1:
        message.append(f"{label1} 未检测到有效的峰对进行厚度计算")
    if not has_results2:
        message.append(f"{label2} 未检测到有效的峰对进行厚度计算")
    
    plt.text(0.5, 0.5, '\n'.join(message), 
             horizontalalignment='center', verticalalignment='center',
             transform=plt.gca().transAxes, fontsize=12)
    plt.axis('off')

plt.tight_layout()
plt.show()

# 打印结果摘要
print("外延层厚度分析结果摘要")

print(f"\n数据基本信息:")
print(f"{label1}: {len(df_filtered1)} 个数据点, 峰数量: {len(peak_wavelengths1)}")
print(f"{label2}: {len(df_filtered2)} 个数据点, 峰数量: {len(peak_wavelengths2)}")

print(f"\n厚度计算结果对比:")

has_results1 = not results_df1.empty
has_results2 = not results_df2.empty

if has_results1 and has_results2:
    print(f"{label1}:")
    print(f"简单平均厚度: {mean_thickness1:.3f} ± {std_thickness1:.3f} μm")
    print(f"加权平均厚度: {weighted_mean1:.3f} ± {weighted_sigma1:.3f} μm")
    print(f"数据点数量: {len(results_df1)}")
    
    print(f"\n{label2}:")
    print(f"简单平均厚度: {mean_thickness2:.3f} ± {std_thickness2:.3f} μm")
    print(f"加权平均厚度: {weighted_mean2:.3f} ± {weighted_sigma2:.3f} μm")
    print(f"数据点数量: {len(results_df2)}")
    
    diff = abs(mean_thickness1 - mean_thickness2)
    avg = (mean_thickness1 + mean_thickness2) / 2
    rel_diff = (diff / avg) * 100 if avg > 0 else np.nan
    
    print(f"\n两者差异:")
    print(f"绝对差异: {diff:.3f} μm")
    if not np.isnan(rel_diff):
        print(f"相对差异: {rel_diff:.2f}%")
else:
    if not has_results1:
        print(f"{label1}: 未检测到有效的峰对进行厚度计算")
    if not has_results2:
        print(f"{label2}: 未检测到有效的峰对进行厚度计算")

print("\n分析完成")


# 新增：综合两个附件数据计算最终外延层厚度区间
print("\n====== 外延层厚度综合分析 ======")
if has_results1 and has_results2:
    # 合并两个文件的厚度数据和误差
    all_thickness = np.concatenate([thickness_values1, thickness_values2])
    all_sigma = np.concatenate([sigma_values1, sigma_values2])
    
    # 计算总体统计参数
    total_mean = np.mean(all_thickness)
    total_std = np.std(all_thickness, ddof=1)
    
    # 计算加权综合结果
    valid = all_sigma > 0
    if valid.sum() > 0:
        weights = 1.0 / (all_sigma[valid] ** 2)
        weighted_total_mean = np.sum(weights * all_thickness[valid]) / np.sum(weights)
        weighted_total_sigma = np.sqrt(1.0 / np.sum(weights))
    else:
        weighted_total_mean = total_mean
        weighted_total_sigma = total_std / np.sqrt(len(all_thickness)) if len(all_thickness) > 0 else 0
    
    # 确定厚度区间（95%置信区间：均值±2倍标准差）
    thickness_lower = weighted_total_mean - 2 * weighted_total_sigma
    thickness_upper = weighted_total_mean + 2 * weighted_total_sigma
    
    print(f"综合两个附件数据的厚度分析结果:")
    print(f"所有有效厚度数据点数量: {len(all_thickness)}")
    print(f"简单平均厚度: {total_mean:.3f} ± {total_std:.3f} μm")
    print(f"加权平均厚度: {weighted_total_mean:.3f} ± {weighted_total_sigma:.3f} μm")
    print(f"外延层厚度区间 (95%置信区间): [{thickness_lower:.3f}, {thickness_upper:.3f}] μm")
elif has_results1:
    # 仅使用第一个附件数据
    thickness_lower = weighted_mean1 - 2 * weighted_sigma1
    thickness_upper = weighted_mean1 + 2 * weighted_sigma1
    print(f"仅使用{label1}数据的厚度区间 (95%置信区间): [{thickness_lower:.3f}, {thickness_upper:.3f}] μm")
elif has_results2:
    # 仅使用第二个附件数据
    thickness_lower = weighted_mean2 - 2 * weighted_sigma2
    thickness_upper = weighted_mean2 + 2 * weighted_sigma2
    print(f"仅使用{label2}数据的厚度区间 (95%置信区间): [{thickness_lower:.3f}, {thickness_upper:.3f}] μm")
else:
    print("无法计算厚度区间：两个附件均未获得有效厚度数据")