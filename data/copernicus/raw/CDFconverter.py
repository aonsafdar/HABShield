import argparse
import xarray as xr


def main():
    parser = argparse.ArgumentParser(description="Convert a netCDF file to CSV format")
    parser.add_argument("input_file", help="Path to the input netCDF file")
    parser.add_argument("output_file", help="Path to the output CSV file")
    args = parser.parse_args()

    # Only one line: DS["variable_name"].to_dataframe().to_csv("output_filename.csv")

    # Read the netCDF file
    ds = xr.open_dataset(args.input_file)
    # Convert the dataset to a DataFrame and save it as a CSV file
    ds.to_dataframe().to_csv(args.output_file)
    print(f"Converted {args.input_file} to {args.output_file}")


if __name__ == "__main__":
    main()
