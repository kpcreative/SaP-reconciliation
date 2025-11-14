import pandas as pd
import argparse
import os

def main():
    parser = argparse.ArgumentParser(description="Remove duplicate rows from a CSV file.")
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--output", help="Path to save cleaned CSV (default: input_clean.csv)")
    args = parser.parse_args()

    # Load CSV
    df = pd.read_csv(args.input)

    print(f"Original rows: {len(df)}")

    # Drop duplicates
    df_clean = df.drop_duplicates().reset_index(drop=True)

    print(f"After removing duplicates: {len(df_clean)}")

    # Default output filename if not provided
    if not args.output:
        base, ext = os.path.splitext(args.input)
        args.output = f"{base}_clean{ext}"

    # Save cleaned file
    df_clean.to_csv(args.output, index=False)
    print(f"Cleaned CSV saved to: {args.output}")

if __name__ == "__main__":
    main()
