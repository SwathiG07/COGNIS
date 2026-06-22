import json
import polars as pl
import duckdb

def profile_dataset(file_path: str) -> dict:
    """
    Profiles a dataset using Polars and DuckDB.
    Returns a dictionary containing schema and summary statistics.
    """
    try:
        if file_path.endswith('.csv'):
            df = pl.read_csv(file_path, infer_schema_length=10000, ignore_errors=True)
        elif file_path.endswith('.parquet'):
            df = pl.read_parquet(file_path)
        else:
            raise ValueError("Unsupported file format. Use CSV or Parquet.")
            
        row_count = df.height
        column_count = df.width
        
        # Schema profiling
        schema = []
        for col_name, dtype in df.schema.items():
            col_data = df[col_name]
            null_count = col_data.null_count()
            
            stats = {
                "name": col_name,
                "type": str(dtype),
                "null_count": null_count,
                "null_percent": round((null_count / row_count) * 100, 2) if row_count > 0 else 0,
            }
            
            # Numeric stats
            if dtype in [pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Float32, pl.Float64]:
                stats["min"] = float(col_data.min()) if col_data.min() is not None else None
                stats["max"] = float(col_data.max()) if col_data.max() is not None else None
                stats["mean"] = float(col_data.mean()) if col_data.mean() is not None else None
                stats["unique_count"] = col_data.n_unique()
            
            # Categorical/String stats
            elif dtype == pl.String:
                stats["unique_count"] = col_data.n_unique()
                stats["cardinality_ratio"] = round(stats["unique_count"] / row_count, 4) if row_count > 0 else 0
                
            schema.append(stats)
            
        return {
            "row_count": row_count,
            "column_count": column_count,
            "columns": schema
        }
        
    except Exception as e:
        print(f"Error profiling dataset: {e}")
        return {"error": str(e)}
