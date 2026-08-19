import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

np.random.seed(42)

n_quick = 6000  
n_full = 3000   

quick_service_times = np.random.poisson(lam=15, size=n_quick)
full_service_times = np.random.poisson(lam=45, size=n_full)

population_wait_times = np.concatenate([quick_service_times, full_service_times])

true_population_mean = np.mean(population_wait_times)

plt.figure(figsize=(12, 6))
plt.hist(population_wait_times, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
plt.axvline(true_population_mean, color='red', linestyle='--', linewidth=2, 
           label=f'Population Mean: {true_population_mean:.2f} min')
plt.xlabel('Wait Time (minutes)')
plt.ylabel('Frequency')
plt.title('Population Distribution of Customer Wait Times (n=9000)')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

n_samples = 500
sample_size = 30
sample_means = []

for i in range(n_samples):
    sample = np.random.choice(population_wait_times, size=sample_size, replace=False)
    sample_means.append(np.mean(sample))

sample_means = np.array(sample_means)

plt.figure(figsize=(12, 6))
plt.hist(sample_means, bins=30, alpha=0.7, color='green', edgecolor='black', density=True)
plt.axvline(np.mean(sample_means), color='red', linestyle='--', linewidth=2, 
           label=f'Sampling Dist Mean: {np.mean(sample_means):.2f} min')

x = np.linspace(np.min(sample_means), np.max(sample_means), 100)
y = stats.norm.pdf(x, np.mean(sample_means), np.std(sample_means))
plt.plot(x, y, 'r-', linewidth=2, label='Normal Distribution Fit')

plt.xlabel('Sample Mean Wait Time (minutes)')
plt.ylabel('Density')
plt.title('Sampling Distribution of Sample Means (n=500 samples, size=30 each)')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

print(f"Sampling Distribution Mean: {np.mean(sample_means):.2f} minutes")
print(f"Sampling Distribution Std: {np.std(sample_means):.2f} minutes")

print(f"True Population Mean: {true_population_mean:.2f} minutes")
print(f"Quick Service Mean: {np.mean(quick_service_times):.2f} minutes")
print(f"Full Service Mean: {np.mean(full_service_times):.2f} minutes")

print(" COMPARISON AND CENTRAL LIMIT THEOREM DEMONSTRATION ")
print(f"True Population Mean: {true_population_mean:.2f} minutes")
print(f"Sampling Distribution Mean: {np.mean(sample_means):.2f} minutes")
print(f"Difference: {abs(true_population_mean - np.mean(sample_means)):.2f} minutes")
print(f"Standard Error: {np.std(sample_means):.2f} minutes")
print(f"Expected Standard Error: {np.std(population_wait_times)/np.sqrt(sample_size):.2f} minutes")

print(f"\n DISTRIBUTION SHAPES ")
print(f"Population Skewness: {stats.skew(population_wait_times):.2f}")
print(f"Sampling Distribution Skewness: {stats.skew(sample_means):.2f}")
