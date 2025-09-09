from sdv.single_table import CTGANSynthesizer
from sdv.metadata import SingleTableMetadata
import pandas as pd

# Load the prepared base salary dataset
train_df = pd.read_csv('base_synthetic_data.csv')

# Automatically detect metadata from the training DataFrame
metadata = SingleTableMetadata()
metadata.detect_from_dataframe(train_df)

# Best epoch value determined from prior hyperparameter tuning
best_epochs = 300  

# Initialise and train the CTGAN synthesizer using the best epoch setting
ctgan = CTGANSynthesizer(
    metadata=metadata,
    epochs=best_epochs,
    verbose=True
)
ctgan.fit(train_df)

# Generate synthetic age–salary records at scale
synthetic_df = ctgan.sample(1_000_000)

# Export the generated synthetic dataset
synthetic_df.to_csv('age_salary_synthetic_data.csv', index=False)