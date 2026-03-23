"""
验证缺陷2修复：异常值处理使用3倍标准差
问题分析：测试代码使用独立随机种子，与pipeline内部数据不一致
"""
import numpy as np
import pandas as pd

# 关键问题：测试代码与pipeline使用不同的随机序列
# pipeline使用 np.random.seed(42) 在方法内部，而测试用例独立设置种子

print("=" * 60)
print("验证异常值处理 - 控制随机种子保证一致性")
print("=" * 60)

# 重置随机种子并生成数据（与pipeline内部完全相同）
np.random.seed(42)
n_samples = 1000
income = np.random.normal(50000, 20000, n_samples)

# 计算3倍标准差（真实值）
mean_inc = np.mean(income)
std_inc = np.std(income, ddof=1)
lower_3std = mean_inc - 3 * std_inc
upper_3std = mean_inc + 3 * std_inc

print(f"原始数据统计：")
print(f"  均值: {mean_inc:.2f}")
print(f"  标准差: {std_inc:.2f}")
print(f"  3倍标准差范围: [{lower_3std:.2f}, {upper_3std:.2f}]")
print(f"  原始min: {income.min():.2f}, 原始max: {income.max():.2f}")

# 应用修复：3倍标准差裁剪
income_clipped = np.clip(income, lower_3std, upper_3std)
print(f"\n3倍标准差裁剪后：")
print(f"  裁剪后min: {income_clipped.min():.2f}, 裁剪后max: {income_clipped.max():.2f}")
print(f"  最小值在范围内？ {income_clipped.min() >= lower_3std - 1e-10}")
print(f"  最大值在范围内？ {income_clipped.max() <= upper_3std + 1e-10}")

# 对比：2倍标准差裁剪（原缺陷）
lower_2std = mean_inc - 2 * std_inc
upper_2std = mean_inc + 2 * std_inc
income_2std = np.clip(income, lower_2std, upper_2std)
print(f"\n(对比)2倍标准差裁剪：")
print(f"  范围: [{lower_2std:.2f}, {upper_2std:.2f}]")
print(f"  裁剪后min: {income_2std.min():.2f}, 裁剪后max: {income_2std.max():.2f}")

# 现在验证exercise.py中的实现
from exercise import MachineLearningPipeline

print("\n" + "=" * 60)
print("验证exercise.py的实现")
print("=" * 60)

pipeline = MachineLearningPipeline(random_state=42)

# 生成与pipeline内部相同的测试数据
np.random.seed(42)  # 与pipeline相同的种子
n_samples = 1000
test_age = np.random.randint(18, 80, n_samples).astype(float)
test_income = np.random.normal(50000, 20000, n_samples)
test_education = np.random.choice(['high_school', 'bachelor', 'phd'], n_samples)
test_employment = np.random.randint(0, 40, n_samples)
test_debt = np.random.uniform(0, 1, n_samples)

# 与pipeline相同的缺失值模式
test_age[:50] = np.nan
test_income[100:150] = np.nan
test_debt[200:220] = np.nan

# 目标变量
age_series = pd.Series(test_age)
test_target = ((age_series.fillna(age_series.mean()) > 40).astype(int) &
              (pd.Series(test_income) > 50000)).astype(int)

test_df = pd.DataFrame({
    'age': test_age,
    'income': test_income,
    'education': test_education,
    'employment_years': test_employment,
    'debt_ratio': test_debt,
    'target': test_target
})

# 计算裁剪前的3倍标准差（使用相同的nan跳过逻辑）
pre_mean = test_df['income'].mean(skipna=True)
pre_std = test_df['income'].std(skipna=True)
expected_low = pre_mean - 3 * pre_std
expected_high = pre_mean + 3 * pre_std

print(f"\n输入数据的income统计(裁剪前):")
print(f"  均值: {pre_mean:.2f}")
print(f"  标准差: {pre_std:.2f}")
print(f"  预期裁剪范围: [{expected_low:.2f}, {expected_high:.2f}]")
print(f"  原始min: {test_df['income'].min():.2f}, 原始max: {test_df['income'].max():.2f}")

# 执行pipeline处理
processed_df = pipeline.load_and_preprocess(data=test_df)

print(f"\n经过pipeline处理后:")
print(f"  实际min: {processed_df['income'].min():.2f}")
print(f"  实际max: {processed_df['income'].max():.2f}")

# 验证结果
min_ok = processed_df['income'].min() >= expected_low - 1e-10
max_ok = processed_df['income'].max() <= expected_high + 1e-10

print(f"\n验证结果：")
print(f"  最小值符合3倍标准差？ {min_ok}")
print(f"  最大值符合3倍标准差？ {max_ok}")

# 进一步验证：裁剪是在3倍标准差而不是2倍
is_3std_effective = processed_df['income'].min() < (pre_mean - 2 * pre_std) or \
                    processed_df['income'].max() > (pre_mean + 2 * pre_std)

print(f"\n额外验证：3倍标准差比2倍标准差更宽松吗？ {is_3std_effective}")
print(f"  2倍范围: [{pre_mean - 2 * pre_std:.2f}, {pre_mean + 2 * pre_std:.2f}]")
print(f"  实际数据min是否超出2倍下界？ {processed_df['income'].min() < (pre_mean - 2 * pre_std)}")
print(f"  实际数据max是否超出2倍上界？ {processed_df['income'].max() > (pre_mean + 2 * pre_std)}")

if min_ok and max_ok and is_3std_effective:
    print("\n✓ 缺陷2修复验证通过！确实使用了3倍标准差！")
else:
    print("\n✗ 存在问题！")
    if not is_3std_effective:
        print("  警告：可能仍在使用2倍标准差或数据本身不需要裁剪到3倍以外")