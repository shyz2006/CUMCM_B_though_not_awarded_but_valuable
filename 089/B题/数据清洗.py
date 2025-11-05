import pandas as pd
import numpy as np

df1 = pd.read_excel(r'.\\B题\附件\附件1.xlsx')
df2 = pd.read_excel(r'.\\B题\附件\附件2.xlsx')
df3 = pd.read_excel(r'.\\B题\附件\附件3.xlsx')
df4 = pd.read_excel(r'.\\B题\附件\附件4.xlsx')

'''数据清洗1'''
# 将波数转换为波长 (纳米)：波长(nm) = 10^7 / 波数(cm⁻¹)
df1['波长 (nm)'] = 10**7 / df1['波数 (cm-1)']
# 处理反射率数据：将超过100%的数据限制为100%
df1['清洗后的反射率 (%)'] = np.minimum(df1['反射率 (%)'], 100)
# 重新排列列的顺序
df_clean = df1[['波长 (nm)', '清洗后的反射率 (%)']].copy()
#按波长升序排列
df_clean=df_clean.sort_values(by='波长 (nm)',ascending=True)
# 保存清洗后的数据
df_clean.to_excel('数据清洗后的附件1.xlsx', index=False)
print("\n数据已保存到 '数据清洗后的附件1.xlsx'")


'''数据清洗2'''
# 将波数转换为波长 (纳米)：波长(nm) = 10^7 / 波数(cm⁻¹)
df2['波长 (nm)'] = 10**7 / df2['波数 (cm-1)']
# 处理反射率数据：将超过100%的数据限制为100%
df2['清洗后的反射率 (%)'] = np.minimum(df2['反射率 (%)'], 100)
# 重新排列列的顺序
df_clean = df2[['波长 (nm)', '清洗后的反射率 (%)']].copy()
#按波长升序排列
df_clean=df_clean.sort_values(by='波长 (nm)',ascending=True)
# 保存清洗后的数据
df_clean.to_excel('数据清洗后的附件2.xlsx', index=False)
print("\n数据已保存到 '数据清洗后的附件2.xlsx'")


'''数据清洗3'''
# 将波数转换为波长 (纳米)：波长(nm) = 10^7 / 波数(cm⁻¹)
df3['波长 (nm)'] = 10**7 / df3['波数 (cm-1)']
# 处理反射率数据：将超过100%的数据限制为100%
df3['清洗后的反射率 (%)'] = np.minimum(df3['反射率 (%)'], 100)
# 重新排列列的顺序
df_clean = df3[['波长 (nm)', '清洗后的反射率 (%)']].copy()
#按波长升序排列
df_clean=df_clean.sort_values(by='波长 (nm)',ascending=True)
# 保存清洗后的数据
df_clean.to_excel('数据清洗后的附件3.xlsx',index=False)
print("\n数据已保存到 '数据清洗后的附件3.xlsx'")

'''数据清洗4'''
# 将波数转换为波长 (纳米)：波长(nm) = 10^7 / 波数(cm⁻¹)
df4['波长 (nm)'] = 10**7 / df4['波数 (cm-1)']
# 处理反射率数据：将超过100%的数据限制为100%
df4['清洗后的反射率 (%)'] = np.minimum(df4['反射率 (%)'], 100)
# 重新排列列的顺序
df_clean = df4[['波长 (nm)', '清洗后的反射率 (%)']].copy()
#按波长升序排列
df_clean=df_clean.sort_values(by='波长 (nm)',ascending=True)
# 保存清洗后的数据
df_clean.to_excel('数据清洗后的附件4.xlsx', index=False)
print("\n数据已保存到 '数据清洗后的附件4.xlsx'")