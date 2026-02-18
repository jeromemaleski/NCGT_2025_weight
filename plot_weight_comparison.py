import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the merged comparison data
df = pd.read_csv("merged_comparison.csv")

# Extract data
x = df['weight_total_lbs_cp'].values  # Cell phone predicted weight
y = df['weight_total_lbs_gt'].values  # Ground truth weight

# Remove any NaN values
mask = ~(np.isnan(x) | np.isnan(y))
x = x[mask]
y = y[mask]

# Regression through origin: y = slope * x
# slope = sum(x*y) / sum(x^2)
slope = np.sum(x * y) / np.sum(x ** 2)

# Calculate R² for regression through origin
y_pred = slope * x
ss_res = np.sum((y - y_pred) ** 2)
ss_tot = np.sum(y ** 2)  # For regression through origin, use sum(y^2) not sum((y-mean)^2)
r_squared = 1 - (ss_res / ss_tot)

# Calculate RMSE
rmse = np.sqrt(np.mean((y - y_pred) ** 2))

# Create figure
fig, ax = plt.subplots(figsize=(8, 6))

# Scatter plot
ax.scatter(x, y, c='blue', alpha=0.7, edgecolors='none', s=50)

# Regression line through origin
x_line = np.array([0, 50])
y_line = slope * x_line
ax.plot(x_line, y_line, 'r-', linewidth=2)

# Set axis limits to 0-50 for square plot
ax.set_xlim(0, 50)
ax.set_ylim(0, 50)
ax.set_aspect('equal')

# Labels
ax.set_xlabel('Cellphone Protocol Weight (lbs)', fontsize=12)
ax.set_ylabel('Ground Truth Weight (lbs)', fontsize=12)

# Add equation, r², and RMSE text box
textstr = f'y = {slope:.2f}x\n$r^2$ = {r_squared:.2f}\nRMSE = {rmse:.2f} lbs'
props = dict(boxstyle='round', facecolor='white', alpha=0.8)
ax.text(0.95, 0.15, textstr, transform=ax.transAxes, fontsize=11,
        verticalalignment='bottom', horizontalalignment='right', bbox=props)

# Grid
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('plot_weight_comparison.jpg', dpi=150, bbox_inches='tight')
plt.savefig('plot_weight_comparison.png', dpi=150, bbox_inches='tight')
print(f"Graph saved to plot_weight_comparison.jpg and plot_weight_comparison.png")
print(f"\nStatistics:")
print(f"  n = {len(x)}")
print(f"  Slope = {slope:.4f}")
print(f"  R² = {r_squared:.4f}")
print(f"  RMSE = {rmse:.2f} lbs")
