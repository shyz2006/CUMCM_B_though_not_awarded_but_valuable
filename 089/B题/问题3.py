import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, least_squares
from scipy.signal import savgol_filter, find_peaks
import matplotlib.pyplot as plt
from scipy import stats

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False 

# 读取数据文件
df3 = pd.read_excel('数据清洗后的附件3.xlsx')
df4 = pd.read_excel('数据清洗后的附件4.xlsx')

# 处理附件3数据（入射角10度）
print("\n处理附件3数据（入射角10度）...")

# 提取数据
wavelengths_m_3 = df3['波长 (nm)'].values * 1e-9  # 转换为米
reflectivity_3 = df3['清洗后的反射率 (%)'].values

# 数据预处理
R_3 = np.array(reflectivity_3, dtype=float)
if np.nanmax(R_3) > 1.5:  # 百分制转小数
    R_3 = R_3 / 100.0

# 平滑处理
n_3 = len(R_3)
window_3 = 11 if n_3 >= 11 else (n_3 // 2 * 2 + 1)
if window_3 >= 5:
    try:
        R_3 = savgol_filter(R_3, window_3, polyorder=3)
    except Exception:
        pass
R_3 = np.clip(R_3, 0.0, 1.0)  # 限制范围

# Sellmeier色散模型
def silicon_refractive_index(wavelength_um):
    B1, B2, B3 = 10.6684293, 0.0030434748, 1.54133408
    C1, C2, C3 = 0.301516485, 1.13475115, 1104.0
    n_sq = 1 + B1 * wavelength_um**2 / (wavelength_um**2 - C1) + \
           B2 * wavelength_um**2 / (wavelength_um**2 - C2) + \
           B3 * wavelength_um**2 / (wavelength_um**2 - C3)
    return np.sqrt(n_sq)

# Cauchy实部模型
def cauchy_refractive_index_real(wavelength_m, A, B):
    wavelength_um = wavelength_m * 1e6  # 转换为微米
    return A + B / (wavelength_um**2)

# 传输矩阵反射率计算
def precise_transfer_matrix_reflectance(wavelength_m, thickness_m, n_air, n_film_complex, n_substrate, theta_deg):
    theta = np.deg2rad(theta_deg)
    
    # 计算折射角
    sin_theta_film = np.sin(theta) * n_air / n_film_complex
    sin_theta_substrate = np.sin(theta) * n_air / n_substrate
    cos_theta_film = np.sqrt(1 - sin_theta_film**2 + 0j)
    cos_theta_substrate = np.sqrt(1 - sin_theta_substrate**2 + 0j)

    # 计算s和p偏振的Fresnel反射系数
    r01_s = (n_air * np.cos(theta) - n_film_complex * cos_theta_film) / (n_air * np.cos(theta) + n_film_complex * cos_theta_film)
    r12_s = (n_film_complex * cos_theta_film - n_substrate * cos_theta_substrate) / (n_film_complex * cos_theta_film + n_substrate * cos_theta_substrate)
    r01_p = (n_film_complex * np.cos(theta) - n_air * cos_theta_film) / (n_film_complex * np.cos(theta) + n_air * cos_theta_film)
    r12_p = (n_substrate * cos_theta_film - n_film_complex * cos_theta_substrate) / (n_substrate * cos_theta_film + n_film_complex * cos_theta_substrate)

    # 相位差
    delta = 2 * np.pi * n_film_complex * thickness_m * cos_theta_film / wavelength_m

    # 计算总反射系数并平均s和p偏振
    r_total_s = (r01_s + r12_s * np.exp(1j * delta)) / (1 + r01_s * r12_s * np.exp(1j * delta))
    r_total_p = (r01_p + r12_p * np.exp(1j * delta)) / (1 + r01_p * r12_p * np.exp(1j * delta))
    return np.real(0.5 * (np.abs(r_total_s)**2 + np.abs(r_total_p)**2))

# 残差函数
def residuals_3(params):
    thickness_m, A, B, kappa, offset, scale = params
    
    # 计算薄膜复数折射率和衬底折射率
    n_real = cauchy_refractive_index_real(wavelengths_m_3, A, B)
    n_film = n_real + 1j * np.abs(kappa)
    n_substrate = silicon_refractive_index(wavelengths_m_3 * 1e6)
    
    # 计算模型反射率并应用尺度与偏置校正
    R_model = precise_transfer_matrix_reflectance(wavelengths_m_3, thickness_m, 1.0, n_film, n_substrate, 10)
    return scale * R_model + offset - R_3

# 计算置信区间的函数
def calculate_confidence_interval(optim_result, alpha=0.05):
    """
    计算非线性最小二乘拟合参数的置信区间
    
    参数:
    optim_result: least_squares的优化结果对象
    alpha: 显著性水平，默认0.05对应95%置信区间
    
    返回:
    包含每个参数置信区间的数组 [(lower_bound, upper_bound), ...]
    """
    # 计算协方差矩阵
    cost = optim_result.cost
    n_params = len(optim_result.x)
    n_obs = len(optim_result.fun)
    # 自由度
    df = max(0, n_obs - n_params)
    # 估计的协方差矩阵
    if df > 0:
        # 计算协方差矩阵
        try:
            # 计算残差的标准误差
            s_sq = 2 * cost / df
            # 使用雅可比矩阵计算协方差矩阵
            jac = optim_result.jac
            cov = s_sq * np.linalg.inv(np.dot(jac.T, jac))
            # 计算置信区间
            t_value = stats.t.ppf(1 - alpha/2, df)
            # 标准误差
            std_err = np.sqrt(np.diag(cov))
            # 置信区间
            ci_lower = optim_result.x - t_value * std_err
            ci_upper = optim_result.x + t_value * std_err
            return list(zip(ci_lower, ci_upper)), std_err
        except np.linalg.LinAlgError:
            print("警告: 无法计算协方差矩阵，矩阵可能是奇异的")
            return [(param, param) for param in optim_result.x], [0]*n_params
    else:
        print("警告: 自由度不足，无法计算置信区间")
        return [(param, param) for param in optim_result.x], [0]*n_params

# 初始参数估计
peaks_3, _ = find_peaks(R_3, height=np.mean(R_3), distance=10)
theta_rad_3 = np.deg2rad(10)
n_avg_3 = 3.5  # 初始折射率猜测

if len(peaks_3) > 1:
    # 从干涉条纹间距估计厚度
    delta_lambda_3 = np.mean(np.diff(wavelengths_m_3[peaks_3]))
    lambda_avg_3 = np.mean(wavelengths_m_3[peaks_3])
    thickness_estimate_m_3 = (lambda_avg_3**2) / (2 * n_avg_3 * delta_lambda_3 * np.cos(theta_rad_3))
else:
    thickness_estimate_m_3 = 10e-6  # 默认10微米

# 设置初始参数和边界
init_3 = [thickness_estimate_m_3, 3.5, 0.01, 0.01, 0.0, 1.0]  # [厚度, A, B, kappa, offset, scale]
bounds_3 = [(0.01e-6, 200e-6), (2.0, 4.5), (0.0, 0.2), (0.0, 0.5), (-0.2, 0.2), (0.5, 2.0)]

# 差分进化全局优化
def obj_3(x):
    return np.sum(residuals_3(x)**2)

result_de_3 = differential_evolution(obj_3, bounds_3, maxiter=200, popsize=15, tol=1e-4, seed=1, polish=True)
print(f"差分进化最优解: {result_de_3.x}, 目标函数值: {result_de_3.fun}")

# 最小二乘精细拟合
lb_3, ub_3 = zip(*bounds_3)
res_3 = least_squares(residuals_3, result_de_3.x, bounds=(lb_3, ub_3),
                     ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=5000)

print(f"附件3拟合成功: {res_3.success}, 代价函数: {res_3.cost}")
print(f"拟合厚度: {res_3.x[0] * 1e6:.3f} μm, Cauchy参数: A={res_3.x[1]:.4f}, B={res_3.x[2]:.6f}")
print(f"吸收系数kappa: {res_3.x[3]:.6f}, offset: {res_3.x[4]:.6f}, scale: {res_3.x[5]:.6f}")

# 计算置信区间
confidence_intervals_3, std_errors_3 = calculate_confidence_interval(res_3)
param_names = ['厚度 (μm)', 'Cauchy参数A', 'Cauchy参数B', '吸收系数kappa', 'offset', 'scale']

print("\n附件3参数95%置信区间:")
for i, (name, (lower, upper), std_err) in enumerate(zip(param_names, confidence_intervals_3, std_errors_3)):
    if i == 0:  # 厚度转换为微米
        lower *= 1e6
        upper *= 1e6
        std_err *= 1e6
        print(f"{name}: ({lower:.4f}, {upper:.4f}) μm, 标准误差: {std_err:.4f} μm")
    else:
        print(f"{name}: ({lower:.6f}, {upper:.6f}), 标准误差: {std_err:.6f}")

# 生成拟合曲线
thickness_m_3, A_3, B_3, kappa_3, offset_3, scale_3 = res_3.x
n_real_3 = cauchy_refractive_index_real(wavelengths_m_3, A_3, B_3)
n_film_3 = n_real_3 + 1j * np.abs(kappa_3)
n_substrate_3 = silicon_refractive_index(wavelengths_m_3 * 1e6)
R_model_3 = precise_transfer_matrix_reflectance(wavelengths_m_3, thickness_m_3, 1.0, n_film_3, n_substrate_3, 10)
R_fit_3 = scale_3 * R_model_3 + offset_3

# 计算R2值
ss_total_3 = np.sum((R_3 - np.mean(R_3))**2)
ss_residual_3 = np.sum((R_3 - R_fit_3)**2)
r2_score_3 = 1 - (ss_residual_3 / ss_total_3)
print(f"附件3 R²值: {r2_score_3:.6f}")

# 可视化
plt.figure(figsize=(10, 6))
plt.plot(wavelengths_m_3 * 1e9, R_3, 'b-', label='测量反射率')
plt.plot(wavelengths_m_3 * 1e9, R_fit_3, 'r--', label='拟合反射率')
plt.xlabel('波长 (nm)')
plt.ylabel('反射率')
plt.title(f'附件3 - 入射角10° - 拟合厚度: {thickness_m_3*1e6:.3f} μm (95% CI: {confidence_intervals_3[0][0]*1e6:.4f} to {confidence_intervals_3[0][1]*1e6:.4f} μm) - R$^2$: {r2_score_3:.6f}')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 处理附件4数据（入射角15度）
print("\n处理附件4数据（入射角15度）...")

# 提取数据
wavelengths_m_4 = df4['波长 (nm)'].values * 1e-9  # 转换为米
reflectivity_4 = df4['清洗后的反射率 (%)'].values

# 数据预处理
R_4 = np.array(reflectivity_4, dtype=float)
if np.nanmax(R_4) > 1.5:  # 百分制转小数
    R_4 = R_4 / 100.0

# 平滑处理
n_4 = len(R_4)
window_4 = 11 if n_4 >= 11 else (n_4 // 2 * 2 + 1)
if window_4 >= 5:
    try:
        R_4 = savgol_filter(R_4, window_4, polyorder=3)
    except Exception:
        pass
R_4 = np.clip(R_4, 0.0, 1.0)  # 限制范围

# 残差函数
def residuals_4(params):
    thickness_m, A, B, kappa, offset, scale = params
    
    # 计算薄膜复数折射率和衬底折射率
    n_real = cauchy_refractive_index_real(wavelengths_m_4, A, B)
    n_film = n_real + 1j * np.abs(kappa)
    n_substrate = silicon_refractive_index(wavelengths_m_4 * 1e6)
    
    # 计算模型反射率并应用尺度与偏置校正
    R_model = precise_transfer_matrix_reflectance(wavelengths_m_4, thickness_m, 1.0, n_film, n_substrate, 15)
    return scale * R_model + offset - R_4

# 初始参数估计
peaks_4, _ = find_peaks(R_4, height=np.mean(R_4), distance=10)
theta_rad_4 = np.deg2rad(15)
n_avg_4 = 3.5  # 初始折射率猜测

if len(peaks_4) > 1:
    # 从干涉条纹间距估计厚度
    delta_lambda_4 = np.mean(np.diff(wavelengths_m_4[peaks_4]))
    lambda_avg_4 = np.mean(wavelengths_m_4[peaks_4])
    thickness_estimate_m_4 = (lambda_avg_4**2) / (2 * n_avg_4 * delta_lambda_4 * np.cos(theta_rad_4))
else:
    thickness_estimate_m_4 = 10e-6  # 默认10微米

# 设置初始参数和边界
init_4 = [thickness_estimate_m_4, 3.5, 0.01, 0.01, 0.0, 1.0]  # [厚度, A, B, kappa, offset, scale]
bounds_4 = [(0.01e-6, 200e-6), (2.0, 4.5), (0.0, 0.2), (0.0, 0.5), (-0.2, 0.2), (0.5, 2.0)]

# 差分进化全局优化
def obj_4(x):
    return np.sum(residuals_4(x)**2)

result_de_4 = differential_evolution(obj_4, bounds_4, maxiter=200, popsize=15, tol=1e-4, seed=1, polish=True)
print(f"差分进化最优解: {result_de_4.x}, 目标函数值: {result_de_4.fun}")

# 最小二乘精细拟合
lb_4, ub_4 = zip(*bounds_4)
res_4 = least_squares(residuals_4, result_de_4.x, bounds=(lb_4, ub_4),
                     ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=5000)

print(f"附件4拟合成功: {res_4.success}, 代价函数: {res_4.cost}")
print(f"拟合厚度: {res_4.x[0] * 1e6:.3f} μm, Cauchy参数: A={res_4.x[1]:.4f}, B={res_4.x[2]:.6f}")
print(f"吸收系数kappa: {res_4.x[3]:.6f}, offset: {res_4.x[4]:.6f}, scale: {res_4.x[5]:.6f}")

# 计算置信区间
confidence_intervals_4, std_errors_4 = calculate_confidence_interval(res_4)

print("\n附件4参数95%置信区间:")
for i, (name, (lower, upper), std_err) in enumerate(zip(param_names, confidence_intervals_4, std_errors_4)):
    if i == 0:  # 厚度转换为微米
        lower *= 1e6
        upper *= 1e6
        std_err *= 1e6
        print(f"{name}: ({lower:.4f}, {upper:.4f}) μm, 标准误差: {std_err:.4f} μm")
    else:
        print(f"{name}: ({lower:.6f}, {upper:.6f}), 标准误差: {std_err:.6f}")

# 生成拟合曲线
thickness_m_4, A_4, B_4, kappa_4, offset_4, scale_4 = res_4.x
n_real_4 = cauchy_refractive_index_real(wavelengths_m_4, A_4, B_4)
n_film_4 = n_real_4 + 1j * np.abs(kappa_4)
n_substrate_4 = silicon_refractive_index(wavelengths_m_4 * 1e6)
R_model_4 = precise_transfer_matrix_reflectance(wavelengths_m_4, thickness_m_4, 1.0, n_film_4, n_substrate_4, 15)
R_fit_4 = scale_4 * R_model_4 + offset_4

# 计算R2值
ss_total_4 = np.sum((R_4 - np.mean(R_4))**2)
ss_residual_4 = np.sum((R_4 - R_fit_4)**2)
r2_score_4 = 1 - (ss_residual_4 / ss_total_4)
print(f"附件4 R²值: {r2_score_4:.6f}")

# 可视化
plt.figure(figsize=(10, 6))
plt.plot(wavelengths_m_4 * 1e9, R_4, 'b-', label='测量反射率')
plt.plot(wavelengths_m_4 * 1e9, R_fit_4, 'r--', label='拟合反射率')
plt.xlabel('波长 (nm)')
plt.ylabel('反射率')
plt.title(f'附件4 - 入射角15° - 拟合厚度: {thickness_m_4*1e6:.3f} μm (95% CI: {confidence_intervals_4[0][0]*1e6:.4f} to {confidence_intervals_4[0][1]*1e6:.4f} μm) - R$^2$: {r2_score_4:.6f}')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\n所有计算完成!")