import pandas as pd
import re

# Load the cell phone image data
cell_phone_df = pd.read_csv("cell_phone_NCGT_2025.csv")

# Remove false detections (area > 40 in²)
cell_phone_df = cell_phone_df[cell_phone_df['Area (in^2)'] <= 40].reset_index(drop=True)

# Calculate new weight estimate based on geometry
# weight_new_g = (4/3) * (width/2) * area_in * 16.3871
fudge_factor= 1/2
cell_phone_df['Weight_new_g'] = fudge_factor * (4/3) * (cell_phone_df['Width (in)'] / 2) * cell_phone_df['Area (in^2)'] * 16.3871

# Convert new weight from grams to ounces (1 oz = 28.3495 g)
cell_phone_df['Weight_oz'] = cell_phone_df['Weight_new_g'] / 28.3495


def classify_usda(row):
    """
    Classify sweet potato based on USDA standards.
    - No1: Weight 5-22 oz, Diameter 2-3.5 in, Length 3-9 in
    - Jumbo: Larger than No1 thresholds
    - Canner: Weight 1-5 oz, Diameter 1-2 in, Length 2-3 in
    - Discard: Everything else
    """
    weight_oz = row['Weight_oz']
    diameter = row['Width (in)']
    length = row['Length (in)']

    # Check No1 first
    if (5 <= weight_oz <= 22) and (2 <= diameter <= 3.5) and (3 <= length <= 9):
        return 'no1'

    # Check Jumbo (larger than No1 thresholds)
    if (weight_oz > 22) or (diameter > 3.5) or (length > 9):
        return 'jumbo'

    # Check Canner (any one criterion qualifies)
    if (1 <= weight_oz < 5) or (1 <= diameter < 2) or (2 <= length < 3):
        return 'canner'

    # Everything else is discard
    return 'discard'


cell_phone_df['USDA_class'] = cell_phone_df.apply(classify_usda, axis=1)


def parse_filename(filename):
    """
    Parse filename with pattern: Trial name_Plot number_Rep_Clone_Photo number_date time
    Example: 25NCGT0016CUN_00102_1_Orleans_G2_Left 1_2025-12-17 11_35_23
    """
    parts = filename.split('_')

    # Plot number is the second part (remove leading zeros)
    plot_number = int(parts[1])

    # Clone name starts at index 3 and continues until we hit photo number (has space) or date
    clone_parts = []
    for part in parts[3:]:
        # Stop if part contains a space (photo number like "Left 1") or is a date
        if ' ' in part or re.match(r'\d{4}-\d{2}-\d{2}', part):
            break
        clone_parts.append(part)

    clone_name = '_'.join(clone_parts)

    return plot_number, clone_name

# Apply parsing to extract plot number and clone name
cell_phone_df[['Plot', 'Clone']] = cell_phone_df['Filename'].apply(
    lambda x: pd.Series(parse_filename(x))
)

# Fix typo: Plot 104 should be 105 (typo in original image filenames)
cell_phone_df.loc[cell_phone_df['Plot'] == 104, 'Plot'] = 105

# Show results
print(f"Shape: {cell_phone_df.shape}")
print(f"\nUnique plots: {sorted(cell_phone_df['Plot'].unique())}")
print(f"\nUnique clones: {cell_phone_df['Clone'].unique()}")

# Show USDA classification distribution
print(f"\nUSDA Class distribution:")
print(cell_phone_df['USDA_class'].value_counts())

# Compare original Class vs USDA_class
print(f"\nOriginal Class vs USDA_class crosstab:")
print(pd.crosstab(cell_phone_df['Class'], cell_phone_df['USDA_class']))

print(f"\nSample of classified data (with new weight):")
print(cell_phone_df[['Weight (g)', 'Weight_new_g', 'Weight_oz', 'Width (in)', 'Length (in)', 'Class', 'USDA_class']].head(10))

print(f"\nWeight comparison (old vs new):")
print(f"  Old weight mean: {cell_phone_df['Weight (g)'].mean():.2f} g")
print(f"  New weight mean: {cell_phone_df['Weight_new_g'].mean():.2f} g")
print(f"  Ratio (old/new): {cell_phone_df['Weight (g)'].mean() / cell_phone_df['Weight_new_g'].mean():.2f}")

# Save to CSV
cell_phone_df.to_csv("cell_phone_NCGT_2025_parsed.csv", index=False)
print(f"\nSaved to cell_phone_NCGT_2025_parsed.csv")

# Create summary table by plot and USDA_class (using new weight)
summary_df = cell_phone_df.groupby(['Clone', 'Plot', 'USDA_class']).agg(
    count=('Weight_new_g', 'count'),
    weight=('Weight_new_g', 'sum')
).reset_index()

print(f"\n--- Summary by Plot and USDA Class ---")
print(f"Shape: {summary_df.shape}")
print(summary_df)

# Save summary table
summary_df.to_csv("cell_phone_summary_by_plot.csv", index=False)
print(f"\nSaved to cell_phone_summary_by_plot.csv")

# Load ground truth data
ground_truth_df = pd.read_csv("NCGT_2025_Kinston_Calibration_Data.csv")
print(f"\n--- Ground Truth Data ---")
print(ground_truth_df)

# Pivot cell phone summary to wide format (one row per plot)
summary_wide = summary_df.pivot_table(
    index=['Clone', 'Plot'],
    columns='USDA_class',
    values=['count', 'weight'],
    fill_value=0
).reset_index()

# Flatten column names with _cp suffix
summary_wide.columns = [f"{col[0]}_{col[1]}_cp" if col[1] else col[0] for col in summary_wide.columns]

# Merge with ground truth on Plot
merged_df = summary_wide.merge(ground_truth_df, on='Plot', how='outer')

# Conversion factor: grams to lbs
GRAMS_TO_LBS = 453.592

# --- BUILD FINAL COMPARISON DATAFRAME ---
import numpy as np

final_df = pd.DataFrame()

# Identifiers
final_df['Plot'] = merged_df['Plot']
final_df['Clone'] = merged_df['Clone']

# Counts - Cell Phone
final_df['count_canner_cp'] = merged_df['count_canner_cp'].fillna(0).astype(int)
final_df['count_no1_cp'] = merged_df['count_no1_cp'].fillna(0).astype(int)
final_df['count_jumbo_cp'] = merged_df['count_jumbo_cp'].fillna(0).astype(int)
final_df['count_discard_cp'] = merged_df['count_discard_cp'].fillna(0).astype(int) if 'count_discard_cp' in merged_df.columns else 0

# Counts - Ground Truth
final_df['count_canner_gt'] = merged_df['Count_Canner'].fillna(0).astype(int)
final_df['count_no1_gt'] = merged_df['Count_1'].fillna(0).astype(int)
final_df['count_jumbo_gt'] = merged_df['Count_Jumbo'].fillna(0).astype(int)

# Total counts
final_df['count_total_cp'] = final_df['count_canner_cp'] + final_df['count_no1_cp'] + final_df['count_jumbo_cp']
final_df['count_total_gt'] = final_df['count_canner_gt'] + final_df['count_no1_gt'] + final_df['count_jumbo_gt']
final_df['count_total_diff'] = final_df['count_total_cp'] - final_df['count_total_gt']

# Count differences by category
final_df['count_canner_diff'] = final_df['count_canner_cp'] - final_df['count_canner_gt']
final_df['count_no1_diff'] = final_df['count_no1_cp'] - final_df['count_no1_gt']
final_df['count_jumbo_diff'] = final_df['count_jumbo_cp'] - final_df['count_jumbo_gt']

# Weights - Cell Phone (convert to lbs)
final_df['weight_canner_lbs_cp'] = merged_df['weight_canner_cp'].fillna(0) / GRAMS_TO_LBS
final_df['weight_no1_lbs_cp'] = merged_df['weight_no1_cp'].fillna(0) / GRAMS_TO_LBS
final_df['weight_jumbo_lbs_cp'] = merged_df['weight_jumbo_cp'].fillna(0) / GRAMS_TO_LBS

# Weights - Ground Truth (convert to lbs)
final_df['weight_canner_lbs_gt'] = merged_df['Weight_Canner'].fillna(0) / GRAMS_TO_LBS
final_df['weight_no1_lbs_gt'] = merged_df['Weight_1'].fillna(0) / GRAMS_TO_LBS
final_df['weight_jumbo_lbs_gt'] = merged_df['Weight_Jumbo'].fillna(0) / GRAMS_TO_LBS

# Total weights
final_df['weight_total_lbs_cp'] = final_df['weight_canner_lbs_cp'] + final_df['weight_no1_lbs_cp'] + final_df['weight_jumbo_lbs_cp']
final_df['weight_total_lbs_gt'] = final_df['weight_canner_lbs_gt'] + final_df['weight_no1_lbs_gt'] + final_df['weight_jumbo_lbs_gt']
final_df['weight_total_lbs_diff'] = final_df['weight_total_lbs_cp'] - final_df['weight_total_lbs_gt']

# Weight differences by category
final_df['weight_canner_lbs_diff'] = final_df['weight_canner_lbs_cp'] - final_df['weight_canner_lbs_gt']
final_df['weight_no1_lbs_diff'] = final_df['weight_no1_lbs_cp'] - final_df['weight_no1_lbs_gt']
final_df['weight_jumbo_lbs_diff'] = final_df['weight_jumbo_lbs_cp'] - final_df['weight_jumbo_lbs_gt']

# --- PRINT COMPARISON TABLES ---
print(f"\n--- Count Comparison ---")
count_cols = ['Plot', 'Clone', 'count_canner_cp', 'count_canner_gt', 'count_no1_cp', 'count_no1_gt',
              'count_jumbo_cp', 'count_jumbo_gt', 'count_total_cp', 'count_total_gt', 'count_total_diff']
print(final_df[count_cols].to_string(index=False))

print(f"\n--- Weight Comparison (lbs) ---")
weight_cols = ['Plot', 'Clone', 'weight_total_lbs_cp', 'weight_total_lbs_gt', 'weight_total_lbs_diff']
print(final_df[weight_cols].to_string(index=False))

# --- CALCULATE METRICS ---
def calc_metrics(estimated, actual, name):
    """Calculate correlation and RMSE."""
    mask = ~(np.isnan(estimated) | np.isnan(actual))
    est = estimated[mask]
    act = actual[mask]
    if len(est) < 2:
        print(f"\n{name}: Not enough data points")
        return
    correlation = np.corrcoef(est, act)[0, 1]
    rmse = np.sqrt(np.mean((est - act) ** 2))
    mae = np.mean(np.abs(est - act))
    bias = np.mean(est - act)
    print(f"\n{name}:")
    print(f"  n = {len(est)}, Correlation (r) = {correlation:.4f}, RMSE = {rmse:.2f}, MAE = {mae:.2f}, Bias = {bias:+.2f}")

print(f"\n--- Count Metrics ---")
calc_metrics(final_df['count_canner_cp'].values.astype(float), final_df['count_canner_gt'].values.astype(float), 'Canner Count')
calc_metrics(final_df['count_no1_cp'].values.astype(float), final_df['count_no1_gt'].values.astype(float), 'No1 Count')
calc_metrics(final_df['count_jumbo_cp'].values.astype(float), final_df['count_jumbo_gt'].values.astype(float), 'Jumbo Count')
calc_metrics(final_df['count_total_cp'].values.astype(float), final_df['count_total_gt'].values.astype(float), 'Total Count')

print(f"\n--- Weight Metrics (lbs) ---")
calc_metrics(final_df['weight_canner_lbs_cp'].values, final_df['weight_canner_lbs_gt'].values, 'Canner Weight')
calc_metrics(final_df['weight_no1_lbs_cp'].values, final_df['weight_no1_lbs_gt'].values, 'No1 Weight')
calc_metrics(final_df['weight_jumbo_lbs_cp'].values, final_df['weight_jumbo_lbs_gt'].values, 'Jumbo Weight')
calc_metrics(final_df['weight_total_lbs_cp'].values, final_df['weight_total_lbs_gt'].values, 'Total Weight')

# --- SUMMARY ---
print(f"\n--- Overall Summary ---")
print(f"Total Count CP: {final_df['count_total_cp'].sum()}, GT: {final_df['count_total_gt'].sum()}, Diff: {final_df['count_total_diff'].sum():+d}")
print(f"Total Weight CP: {final_df['weight_total_lbs_cp'].sum():.2f} lbs, GT: {final_df['weight_total_lbs_gt'].sum():.2f} lbs, Diff: {final_df['weight_total_lbs_diff'].sum():+.2f} lbs")

# Save final comparison
final_df.to_csv("merged_comparison.csv", index=False)
print(f"\nSaved merged data to merged_comparison.csv")
