"""
generate_dataset.py
===================
Jalankan script ini SEKALI untuk membuat file flood_prediction.csv
yang dibutuhkan oleh notebook tim3_disaster_climate_ai_COMPLETE.ipynb

Cara pakai:
    python generate_dataset.py

Hasil:
    flood_prediction.csv  (taruh di folder yang sama dengan notebook)
"""

import numpy as np
import pandas as pd

SEED = 42
np.random.seed(SEED)
N = 50000  # jumlah baris — sama seperti dataset Kaggle asli

print("=" * 55)
print("  GENERATOR DATASET — Flood Prediction (Sintetis)")
print("  Tim 3 | Disaster & Climate AI | MUNAS APSI-PTMA 2026")
print("=" * 55)
print(f"\nMembuat {N:,} baris data sintetis...")

# ============================================================
# 1. Generate fitur dasar (skala 1–10, distribusi normal)
# ============================================================
def gen_feature(mean=5.0, std=2.0, size=N, low=1, high=10):
    """Generate fitur dengan distribusi normal, di-clip ke [low, high]."""
    return np.clip(np.random.normal(mean, std, size), low, high)

MonsoonIntensity              = gen_feature(5.5, 2.2)
TopographyDrainage            = gen_feature(5.0, 2.0)
RiverManagement               = gen_feature(5.0, 2.0)
Deforestation                 = gen_feature(5.0, 2.0)
Urbanization                  = gen_feature(5.0, 2.1)
ClimateChange                 = gen_feature(5.0, 1.8)
DamsQuality                   = gen_feature(5.0, 2.0)
Siltation                     = gen_feature(5.0, 2.0)
AgriculturalPractices         = gen_feature(5.0, 1.9)
Encroachments                 = gen_feature(5.0, 2.0)
IneffectiveDisasterPreparedness = gen_feature(5.0, 2.0)
DrainageSystems               = gen_feature(5.0, 2.0)
CoastalVulnerability          = gen_feature(4.5, 2.2)
Landslides                    = gen_feature(4.0, 2.0)
Watersheds                    = gen_feature(5.0, 2.0)
DeterioratingInfrastructure   = gen_feature(5.0, 2.0)
PopulationScore               = gen_feature(5.0, 2.1)
WetlandLoss                   = gen_feature(4.5, 2.0)
InadequatePlanning            = gen_feature(5.0, 2.0)
PoliticalFactors              = gen_feature(5.0, 1.8)

# ============================================================
# 2. Hitung FloodProbability secara realistis
#    - Faktor positif (naikkan risiko): monsun, deforestasi, urbanisasi, dsb
#    - Faktor negatif (turunkan risiko): kualitas bendungan, drainase, respons pemerintah
# ============================================================
score = (
    0.12 * MonsoonIntensity
  + 0.10 * Deforestation
  + 0.09 * Urbanization
  + 0.08 * ClimateChange
  + 0.07 * IneffectiveDisasterPreparedness
  + 0.06 * CoastalVulnerability
  + 0.05 * Encroachments
  + 0.05 * InadequatePlanning
  + 0.04 * PopulationScore
  + 0.04 * TopographyDrainage
  + 0.04 * Landslides
  + 0.04 * Siltation
  + 0.03 * WetlandLoss
  + 0.03 * AgriculturalPractices
  + 0.03 * PoliticalFactors
  + 0.03 * DeterioratingInfrastructure
  - 0.07 * DamsQuality
  - 0.07 * DrainageSystems
  - 0.05 * RiverManagement
  - 0.04 * Watersheds
)

# Normalisasi ke rentang 0.0 – 1.0
score_min, score_max = score.min(), score.max()
FloodProbability = (score - score_min) / (score_max - score_min)

# Tambahkan noise kecil agar tidak terlalu deterministik
FloodProbability += np.random.normal(0, 0.02, N)
FloodProbability = np.clip(FloodProbability, 0.0, 1.0).round(4)

# ============================================================
# 3. Susun DataFrame
# ============================================================
df = pd.DataFrame({
    'MonsoonIntensity'              : MonsoonIntensity.round(0).astype(int),
    'TopographyDrainage'            : TopographyDrainage.round(0).astype(int),
    'RiverManagement'               : RiverManagement.round(0).astype(int),
    'Deforestation'                 : Deforestation.round(0).astype(int),
    'Urbanization'                  : Urbanization.round(0).astype(int),
    'ClimateChange'                 : ClimateChange.round(0).astype(int),
    'DamsQuality'                   : DamsQuality.round(0).astype(int),
    'Siltation'                     : Siltation.round(0).astype(int),
    'AgriculturalPractices'         : AgriculturalPractices.round(0).astype(int),
    'Encroachments'                 : Encroachments.round(0).astype(int),
    'IneffectiveDisasterPreparedness': IneffectiveDisasterPreparedness.round(0).astype(int),
    'DrainageSystems'               : DrainageSystems.round(0).astype(int),
    'CoastalVulnerability'          : CoastalVulnerability.round(0).astype(int),
    'Landslides'                    : Landslides.round(0).astype(int),
    'Watersheds'                    : Watersheds.round(0).astype(int),
    'DeterioratingInfrastructure'   : DeterioratingInfrastructure.round(0).astype(int),
    'PopulationScore'               : PopulationScore.round(0).astype(int),
    'WetlandLoss'                   : WetlandLoss.round(0).astype(int),
    'InadequatePlanning'            : InadequatePlanning.round(0).astype(int),
    'PoliticalFactors'              : PoliticalFactors.round(0).astype(int),
    'FloodProbability'              : FloodProbability,
})

# ============================================================
# 4. Validasi
# ============================================================
print(f"\nShape          : {df.shape}")
print(f"Kolom          : {len(df.columns)}")
print(f"Missing values : {df.isnull().sum().sum()}")
print(f"\nDistribusi FloodProbability:")
print(f"  Min  : {df['FloodProbability'].min():.4f}")
print(f"  Max  : {df['FloodProbability'].max():.4f}")
print(f"  Mean : {df['FloodProbability'].mean():.4f}")
print(f"  Std  : {df['FloodProbability'].std():.4f}")

# Distribusi kategori risiko
low    = (df['FloodProbability'] < 0.3).sum()
medium = ((df['FloodProbability'] >= 0.3) & (df['FloodProbability'] < 0.6)).sum()
high   = (df['FloodProbability'] >= 0.6).sum()
print(f"\nKategori risiko:")
print(f"  Low    (< 0.3)  : {low:,}  ({low/N*100:.1f}%)")
print(f"  Medium (0.3–0.6): {medium:,}  ({medium/N*100:.1f}%)")
print(f"  High   (> 0.6)  : {high:,}  ({high/N*100:.1f}%)")

# ============================================================
# 5. Simpan CSV
# ============================================================
output_file = 'train.csv'
df.to_csv(output_file, index=False)
print(f"\n{'='*55}")
print(f"  ✅ File berhasil dibuat: {output_file}")
print(f"  Ukuran: {df.memory_usage(deep=True).sum() / 1024:.1f} KB (in-memory)")
print(f"{'='*55}")
print("\nLangkah selanjutnya:")
print("  1. Pastikan flood_prediction.csv ada di folder yang sama dengan notebook")
print("  2. Buka Jupyter Notebook")
print("  3. Jalankan: Kernel → Restart & Run All")
print("\nSelesai!")
