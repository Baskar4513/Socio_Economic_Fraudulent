import pandas as pd
import numpy as np

# Define reference salary statistics by age group
def get_salary_reference_df():
    """
    Returns a DataFrame containing reference salary statistics
    (percentiles, average, and sample size) for defined age groups.
    """
    salary_data = {
        'Age Group': ['<24', '25-34', '35-44', '45-54', '55+'],
        'Age Min': [18, 25, 35, 45, 55],
        'Age Max': [24, 34, 44, 54, 100],
        'Percentile_10': [2925, 2925, 2925, 2925, 2925],
        'Percentile_75': [8952, 10800, 13833, 11978, 10403],
        'Percentile_90': [8952, 18885, 25229, 23008, 18751],
        'Average': [4428, 8085, 10332, 8949, 7773],
        'Samples': [2000, 4000, 3000, 2000, 1000]
    }
    return pd.DataFrame(salary_data)

# Generate synthetic age–salary samples for a given age range and salary distribution
def generate_age_salary_samples(age_range, avg_salary, p10, p75, p90, num_samples):
    """
    Generates synthetic salary data for a specified age range using stratified sampling
    across defined percentile bands to reflect realistic income distributions.
    """
    std_dev = (p90 - p10) / 2.56  # Approximate standard deviation (not directly used here)
    ages = np.random.randint(age_range[0], age_range[1] + 1, num_samples)

    # Allocate sample counts for each salary band
    n_60 = int(num_samples * 0.6)   # Core range (p10–p75)
    n_30 = int(num_samples * 0.3)   # Mid-upper range (p75–p90)
    n_08 = int(num_samples * 0.08)  # High earners (p90–2*p90)
    n_02 = num_samples - (n_60 + n_30 + n_08)  # Very high earners (2*p90–4*p90)

    # Generate salaries for each band
    s1 = np.random.uniform(p10, p75, n_60)
    s2 = np.random.uniform(p75, p90, n_30)
    s3 = np.random.uniform(p90, 2 * p90, n_08)
    s4 = np.random.uniform(2 * p90, 4 * p90, n_02)

    # Combine and shuffle salary samples
    salaries = np.concatenate([s1, s2, s3, s4])
    np.random.shuffle(salaries)

    return pd.DataFrame({'Age': ages, 'Salary': salaries.round(0).astype(int)})

# Retrieve reference salary data
ref_df = get_salary_reference_df()

# Generate synthetic salary dataset across all age groups
all_dfs = []
for _, row in ref_df.iterrows():
    df = generate_age_salary_samples(
        age_range=(row['Age Min'], row['Age Max']),
        avg_salary=row['Average'],
        p10=row['Percentile_10'],
        p75=row['Percentile_75'],
        p90=row['Percentile_90'],
        num_samples=row['Samples']
    )
    df['AgeGroup'] = row['Age Group']
    all_dfs.append(df)

# Combine all generated samples into a single DataFrame
train_df = pd.concat(all_dfs, ignore_index=True)

# Export the synthetic base salary dataset to CSV
train_df.to_csv('base_synthetic_data.csv', index=False)