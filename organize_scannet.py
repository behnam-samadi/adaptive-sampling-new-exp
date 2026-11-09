from pathlib import Path
import shutil
from tqdm import tqdm

# --------------------------------------------------
# Configuration
# --------------------------------------------------
base_dir = Path(
    "/mnt/clientshare/samadi/research/DGNet/data/scannet"
)

source_dir = base_dir / "scannet_fully_supervised_preprocessed"
splits_dir = source_dir / "splits"

splits = {
    "train": splits_dir / "scannetv2_train.txt",
    "val": splits_dir / "scannetv2_val.txt",
    "test": splits_dir / "scannetv2_test.txt",
}

# --------------------------------------------------
# Validate paths
# --------------------------------------------------
if not source_dir.is_dir():
    raise FileNotFoundError(f"Source directory not found: {source_dir}")

if not splits_dir.is_dir():
    raise FileNotFoundError(f"Splits directory not found: {splits_dir}")

print("=" * 65)
print("ScanNet dataset organization")
print("=" * 65)
print(f"Source      : {source_dir}")
print(f"Destination : {base_dir}")
print("Operation   : COPY (original files will be preserved)")
print("=" * 65)

# --------------------------------------------------
# Copy files for each split
# --------------------------------------------------
total_listed = 0
total_copied = 0
total_missing = 0
total_errors = 0

for split_name, split_file in splits.items():

    print(f"\n{'-' * 65}")
    print(f"Processing {split_name.upper()} split")
    print(f"{'-' * 65}")

    if not split_file.is_file():
        print(f"ERROR: Split file not found: {split_file}")
        total_errors += 1
        continue

    destination_dir = base_dir / split_name
    destination_dir.mkdir(parents=True, exist_ok=True)

    # Read scene names
    with split_file.open("r", encoding="utf-8") as f:
        scene_names = [
            line.strip()
            for line in f
            if line.strip()
        ]

    copied = 0
    missing = []
    errors = []

    print(f"Scenes listed : {len(scene_names)}")
    print(f"Destination   : {destination_dir}")
    print()

    # Copy with a live progress bar
    for scene_name in tqdm(
        scene_names,
        desc=f"Copying {split_name}",
        unit="file",
        dynamic_ncols=True,
    ):
        source_file = source_dir / f"{scene_name}.pth"
        destination_file = destination_dir / source_file.name

        if not source_file.is_file():
            missing.append(scene_name)
            continue

        try:
            shutil.copy2(source_file, destination_file)
            copied += 1
        except OSError as e:
            errors.append((scene_name, str(e)))

    # Report this split
    print(f"\n{split_name.upper()} summary:")
    print(f"  Scenes listed : {len(scene_names)}")
    print(f"  Files copied  : {copied}")
    print(f"  Missing files : {len(missing)}")
    print(f"  Copy errors   : {len(errors)}")

    if missing:
        print("\n  Missing scene files (first 20):")
        for scene_name in missing[:20]:
            print(f"    {scene_name}.pth")

    if errors:
        print("\n  Copy errors (first 20):")
        for scene_name, error in errors[:20]:
            print(f"    {scene_name}.pth: {error}")

    total_listed += len(scene_names)
    total_copied += copied
    total_missing += len(missing)
    total_errors += len(errors)

# --------------------------------------------------
# Final
