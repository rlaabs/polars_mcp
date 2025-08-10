"""
Polars Core Operations MCP Server
Exposes fundamental Polars operations as individual tools
"""

import polars as pl
from fastmcp import FastMCP, Context
from typing import Dict, List, Optional, Any, Union
import json
from pathlib import Path

# Initialize the FastMCP server
mcp = FastMCP(
    name="Polars Operations Server",
    dependencies=["polars"],
    instructions="""
    This server exposes core Polars DataFrame operations as individual tools.
    
    The LLM should compose these operations to perform data analysis:
    - Load data with read_csv, read_parquet, read_json
    - Transform data with select, filter, with_columns, drop
    - Aggregate with group_by, agg, pivot, melt
    - Join datasets with join, concat
    - Sort and rank with sort, rank
    - Handle nulls with fill_null, drop_nulls
    - Get statistics with describe, value_counts, unique
    
    All operations work on datasets stored in memory by name.
    """
)

# In-memory storage for datasets
datasets: Dict[str, pl.DataFrame] = {}

# ===== DATA I/O OPERATIONS =====

@mcp.tool
async def read_csv(
    file_path: str,
    dataset_name: str,
    separator: str = ",",
    has_header: bool = True,
    # infer_schema_length: Optional[int] = 10000,
    ctx: Context = None
) -> Dict[str, Any]:
    """
    Read a CSV file into a Polars DataFrame.
    
    Args:
        file_path: Path to the CSV file
        dataset_name: Name to store the dataset
        separator: Column separator
        has_header: Whether the first row contains column names
        infer_schema_length: Number of rows to use for schema inference
    """
    try:
        df = pl.read_csv(
            file_path,
            separator=separator,
            has_header=has_header,
            infer_schema_length=10000
        )
        datasets[dataset_name] = df
        
        await ctx.info(f"Loaded {len(df)} rows into '{dataset_name}'")
        
        return {
            "dataset": dataset_name,
            "shape": df.shape,
            "columns": df.columns,
            "dtypes": {col: str(dtype) for col, dtype in df.schema.items()}
        }
    except Exception as e:
        await ctx.error(f"Failed to read CSV: {str(e)}")
        raise

@mcp.tool
async def write_csv(
    dataset_name: str,
    file_path: str,
    separator: str = ",",
    ctx: Context = None
) -> Dict[str, Any]:
    """Write a dataset to CSV file."""
    if dataset_name not in datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found")
    
    df = datasets[dataset_name]
    df.write_csv(file_path, separator=separator)
    
    return {
        "dataset": dataset_name,
        "path": file_path,
        "rows_written": len(df)
    }

# ===== SELECTION AND FILTERING =====

@mcp.tool
async def select(
    dataset_name: str,
    columns: List[str],
    output_name: Optional[str] = None,
    ctx: Context = None
) -> Dict[str, Any]:
    """
    Select specific columns from a dataset.
    
    Args:
        dataset_name: Input dataset name
        columns: List of column names to select
        output_name: Optional name for the result (defaults to modifying input)
    """
    if dataset_name not in datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found")
    
    df = datasets[dataset_name]
    result = df.select(columns)
    
    output = output_name or dataset_name
    datasets[output] = result
    
    return {
        "dataset": output,
        "shape": result.shape,
        "columns": result.columns
    }

@mcp.tool
async def filter(
    dataset_name: str,
    conditions: List[Dict[str, Any]],
    output_name: Optional[str] = None,
    ctx: Context = None
) -> Dict[str, Any]:
    """
    Filter rows based on conditions.
    
    Args:
        dataset_name: Input dataset name
        conditions: List of conditions, each with:
            - column: column name
            - op: operator (eq, ne, gt, lt, ge, le, in, contains)
            - value: value to compare
        output_name: Optional name for the result
    """
    if dataset_name not in datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found")
    
    df = datasets[dataset_name]
    
    # Build filter expressions
    expr = None
    for cond in conditions:
        col = pl.col(cond["column"])
        op = cond["op"]
        val = cond["value"]
        
        if op == "eq":
            cond_expr = col == val
        elif op == "ne":
            cond_expr = col != val
        elif op == "gt":
            cond_expr = col > val
        elif op == "lt":
            cond_expr = col < val
        elif op == "ge":
            cond_expr = col >= val
        elif op == "le":
            cond_expr = col <= val
        elif op == "in":
            cond_expr = col.is_in(val)
        elif op == "contains":
            cond_expr = col.str.contains(val)
        else:
            raise ValueError(f"Unknown operator: {op}")
        
        expr = cond_expr if expr is None else expr & cond_expr
    
    result = df.filter(expr)
    output = output_name or dataset_name
    datasets[output] = result
    
    return {
        "dataset": output,
        "original_rows": len(df),
        "filtered_rows": len(result),
        "shape": result.shape
    }

# ===== COLUMN OPERATIONS =====

@mcp.tool
async def with_columns(
    dataset_name: str,
    expressions: List[Dict[str, Any]],
    output_name: Optional[str] = None,
    ctx: Context = None
) -> Dict[str, Any]:
    """
    Add or modify columns using expressions.
    
    Args:
        dataset_name: Input dataset name
        expressions: List of expressions, each with:
            - name: new column name
            - expr: expression type (literal, col, add, multiply, etc.)
            - args: arguments for the expression
        output_name: Optional name for the result
    """
    if dataset_name not in datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found")
    
    df = datasets[dataset_name]
    
    # Build expressions
    polars_exprs = []
    for expr_def in expressions:
        name = expr_def["name"]
        expr_type = expr_def["expr"]
        args = expr_def.get("args", {})
        
        if expr_type == "literal":
            expr = pl.lit(args["value"]).alias(name)
        elif expr_type == "col":
            expr = pl.col(args["column"]).alias(name)
        elif expr_type == "add":
            expr = (pl.col(args["col1"]) + pl.col(args["col2"])).alias(name)
        elif expr_type == "multiply":
            expr = (pl.col(args["col1"]) * pl.col(args["col2"])).alias(name)
        elif expr_type == "subtract":
            expr = (pl.col(args["col1"]) - pl.col(args["col2"])).alias(name)
        elif expr_type == "divide":
            expr = (pl.col(args["col1"]) / pl.col(args["col2"])).alias(name)
        elif expr_type == "mean":
            expr = pl.col(args["column"]).mean().alias(name)
        elif expr_type == "sum":
            expr = pl.col(args["column"]).sum().alias(name)
        elif expr_type == "count":
            expr = pl.col(args["column"]).count().alias(name)
        elif expr_type == "concat":
            expr = pl.concat_str([pl.col(c) for c in args["columns"]], separator=args.get("separator", "")).alias(name)
        else:
            raise ValueError(f"Unknown expression type: {expr_type}")
        
        polars_exprs.append(expr)
    
    result = df.with_columns(polars_exprs)
    output = output_name or dataset_name
    datasets[output] = result
    
    return {
        "dataset": output,
        "shape": result.shape,
        "new_columns": [e["name"] for e in expressions],
        "all_columns": result.columns
    }

@mcp.tool
async def drop(
    dataset_name: str,
    columns: List[str],
    output_name: Optional[str] = None,
    ctx: Context = None
) -> Dict[str, Any]:
    """Drop specified columns from a dataset."""
    if dataset_name not in datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found")
    
    df = datasets[dataset_name]
    result = df.drop(columns)
    
    output = output_name or dataset_name
    datasets[output] = result
    
    return {
        "dataset": output,
        "dropped_columns": columns,
        "remaining_columns": result.columns,
        "shape": result.shape
    }

@mcp.tool
async def rename(
    dataset_name: str,
    mapping: Dict[str, str],
    output_name: Optional[str] = None,
    ctx: Context = None
) -> Dict[str, Any]:
    """Rename columns in a dataset."""
    if dataset_name not in datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found")
    
    df = datasets[dataset_name]
    result = df.rename(mapping)
    
    output = output_name or dataset_name
    datasets[output] = result
    
    return {
        "dataset": output,
        "renamed": mapping,
        "columns": result.columns
    }

@mcp.tool
async def cast(
    dataset_name: str,
    column: str,
    dtype: str,
    output_name: Optional[str] = None,
    ctx: Context = None
) -> Dict[str, Any]:
    """
    Cast a column to a different data type.
    
    Args:
        dataset_name: Input dataset name
        column: Column to cast
        dtype: Target data type (Int64, Float64, Utf8, Boolean, Date, Datetime)
        output_name: Optional name for the result
    """
    if dataset_name not in datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found")
    
    # Map string dtype to Polars dtype
    dtype_map = {
        "Int64": pl.Int64,
        "Int32": pl.Int32,
        "Float64": pl.Float64,
        "Float32": pl.Float32,
        "Utf8": pl.Utf8,
        "Boolean": pl.Boolean,
        "Date": pl.Date,
        "Datetime": pl.Datetime
    }
    
    if dtype not in dtype_map:
        raise ValueError(f"Unknown dtype: {dtype}")
    
    df = datasets[dataset_name]
    result = df.with_columns(pl.col(column).cast(dtype_map[dtype]))
    
    output = output_name or dataset_name
    datasets[output] = result
    
    return {
        "dataset": output,
        "column": column,
        "new_dtype": dtype,
        "previous_dtype": str(df.schema[column])
    }

# ===== AGGREGATION OPERATIONS =====

@mcp.tool
async def group_by(
    dataset_name: str,
    by: List[str],
    agg: List[Dict[str, str]],
    output_name: str,
    ctx: Context = None
) -> Dict[str, Any]:
    """
    Group by columns and aggregate.
    
    Args:
        dataset_name: Input dataset name
        by: Columns to group by
        agg: List of aggregations, each with 'column' and 'func' (sum, mean, count, min, max, std, var, first, last)
        output_name: Name for the result dataset
    """
    if dataset_name not in datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found")
    
    df = datasets[dataset_name]
    
    # Build aggregation expressions
    agg_exprs = []
    for a in agg:
        col_name = a["column"]
        func = a["func"]
        alias = a.get("alias", f"{col_name}_{func}")
        
        if func == "sum":
            expr = pl.col(col_name).sum().alias(alias)
        elif func == "mean":
            expr = pl.col(col_name).mean().alias(alias)
        elif func == "count":
            expr = pl.col(col_name).count().alias(alias)
        elif func == "min":
            expr = pl.col(col_name).min().alias(alias)
        elif func == "max":
            expr = pl.col(col_name).max().alias(alias)
        elif func == "std":
            expr = pl.col(col_name).std().alias(alias)
        elif func == "var":
            expr = pl.col(col_name).var().alias(alias)
        elif func == "first":
            expr = pl.col(col_name).first().alias(alias)
        elif func == "last":
            expr = pl.col(col_name).last().alias(alias)
        elif func == "n_unique":
            expr = pl.col(col_name).n_unique().alias(alias)
        else:
            raise ValueError(f"Unknown aggregation function: {func}")
        
        agg_exprs.append(expr)
    
    result = df.group_by(by).agg(agg_exprs)
    datasets[output_name] = result
    
    return {
        "dataset": output_name,
        "group_by": by,
        "aggregations": agg,
        "shape": result.shape,
        "columns": result.columns
    }

# ===== JOIN OPERATIONS =====

@mcp.tool
async def join(
    left: str,
    right: str,
    on: Union[str, List[str]],
    how: str = "inner",
    output_name: str = None,
    ctx: Context = None
) -> Dict[str, Any]:
    """
    Join two datasets.
    
    Args:
        left: Left dataset name
        right: Right dataset name
        on: Column(s) to join on
        how: Join type (inner, left, right, outer, cross)
        output_name: Name for the result dataset
    """
    if left not in datasets:
        raise ValueError(f"Left dataset '{left}' not found")
    if right not in datasets:
        raise ValueError(f"Right dataset '{right}' not found")
    
    left_df = datasets[left]
    right_df = datasets[right]
    
    result = left_df.join(right_df, on=on, how=how)
    
    output = output_name or f"{left}_join_{right}"
    datasets[output] = result
    
    return {
        "dataset": output,
        "left_shape": left_df.shape,
        "right_shape": right_df.shape,
        "result_shape": result.shape,
        "join_type": how,
        "join_columns": on if isinstance(on, list) else [on]
    }

@mcp.tool
async def concat(
    dataset_names: List[str],
    how: str = "vertical",
    output_name: str = None,
    ctx: Context = None
) -> Dict[str, Any]:
    """
    Concatenate multiple datasets.
    
    Args:
        dataset_names: List of dataset names to concatenate
        how: Concatenation type (vertical or horizontal)
        output_name: Name for the result dataset
    """
    dfs = []
    for name in dataset_names:
        if name not in datasets:
            raise ValueError(f"Dataset '{name}' not found")
        dfs.append(datasets[name])
    
    if how == "vertical":
        result = pl.concat(dfs, how="vertical")
    elif how == "horizontal":
        result = pl.concat(dfs, how="horizontal")
    else:
        raise ValueError(f"Unknown concat type: {how}")
    
    output = output_name or f"concat_{'_'.join(dataset_names)}"
    datasets[output] = result
    
    return {
        "dataset": output,
        "concatenated": dataset_names,
        "how": how,
        "shape": result.shape
    }

# ===== SORTING AND RANKING =====

@mcp.tool
async def sort(
    dataset_name: str,
    by: List[str],
    descending: Union[bool, List[bool]] = False,
    output_name: Optional[str] = None,
    ctx: Context = None
) -> Dict[str, Any]:
    """Sort dataset by columns."""
    if dataset_name not in datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found")
    
    df = datasets[dataset_name]
    result = df.sort(by, descending=descending)
    
    output = output_name or dataset_name
    datasets[output] = result
    
    return {
        "dataset": output,
        "sorted_by": by,
        "descending": descending
    }

# ===== STATISTICS AND EXPLORATION =====

@mcp.tool
async def describe(
    dataset_name: str,
    percentiles: Optional[List[float]] = None,
    ctx: Context = None
) -> Dict[str, Any]:
    """Get descriptive statistics for numeric columns."""
    if dataset_name not in datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found")
    
    df = datasets[dataset_name]
    desc = df.describe(percentiles=percentiles)
    
    return {
        "dataset": dataset_name,
        "statistics": desc.to_dicts()
    }

@mcp.tool
async def value_counts(
    dataset_name: str,
    column: str,
    sort: bool = True,
    normalize: bool = False,
    ctx: Context = None
) -> Dict[str, Any]:
    """Count unique values in a column."""
    if dataset_name not in datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found")
    
    df = datasets[dataset_name]
    counts = df[column].value_counts(sort=sort)
    
    if normalize:
        total = counts["count"].sum()
        counts = counts.with_columns(
            (pl.col("count") / total).alias("frequency")
        )
    
    return {
        "dataset": dataset_name,
        "column": column,
        "value_counts": counts.to_dicts()
    }

@mcp.tool
async def unique(
    dataset_name: str,
    column: str,
    ctx: Context = None
) -> Dict[str, Any]:
    """Get unique values in a column."""
    if dataset_name not in datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found")
    
    df = datasets[dataset_name]
    unique_vals = df[column].unique().to_list()
    
    return {
        "dataset": dataset_name,
        "column": column,
        "unique_values": unique_vals,
        "n_unique": len(unique_vals)
    }

@mcp.tool
async def null_count(
    dataset_name: str,
    ctx: Context = None
) -> Dict[str, Any]:
    """Count null values in each column."""
    if dataset_name not in datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found")
    
    df = datasets[dataset_name]
    null_counts = {col: df[col].null_count() for col in df.columns}
    
    return {
        "dataset": dataset_name,
        "null_counts": null_counts,
        "total_rows": len(df)
    }

# ===== NULL HANDLING =====

@mcp.tool
async def fill_null(
    dataset_name: str,
    column: str,
    value: Any = None,
    strategy: Optional[str] = None,
    output_name: Optional[str] = None,
    ctx: Context = None
) -> Dict[str, Any]:
    """
    Fill null values in a column.
    
    Args:
        dataset_name: Input dataset name
        column: Column with nulls to fill
        value: Value to fill with (if strategy is None)
        strategy: Fill strategy (forward, backward, mean, median, mode)
        output_name: Optional name for the result
    """
    if dataset_name not in datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found")
    
    df = datasets[dataset_name]
    
    if strategy is None and value is not None:
        result = df.with_columns(pl.col(column).fill_null(value))
    elif strategy == "forward":
        result = df.with_columns(pl.col(column).fill_null(strategy="forward"))
    elif strategy == "backward":
        result = df.with_columns(pl.col(column).fill_null(strategy="backward"))
    elif strategy == "mean":
        mean_val = df[column].mean()
        result = df.with_columns(pl.col(column).fill_null(mean_val))
    elif strategy == "median":
        median_val = df[column].median()
        result = df.with_columns(pl.col(column).fill_null(median_val))
    elif strategy == "mode":
        mode_val = df[column].mode()[0]
        result = df.with_columns(pl.col(column).fill_null(mode_val))
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    output = output_name or dataset_name
    datasets[output] = result
    
    return {
        "dataset": output,
        "column": column,
        "strategy": strategy or "value",
        "fill_value": value,
        "nulls_before": df[column].null_count(),
        "nulls_after": result[column].null_count()
    }

@mcp.tool
async def drop_nulls(
    dataset_name: str,
    subset: Optional[List[str]] = None,
    output_name: Optional[str] = None,
    ctx: Context = None
) -> Dict[str, Any]:
    """Drop rows with null values."""
    if dataset_name not in datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found")
    
    df = datasets[dataset_name]
    result = df.drop_nulls(subset=subset)
    
    output = output_name or dataset_name
    datasets[output] = result
    
    return {
        "dataset": output,
        "rows_before": len(df),
        "rows_after": len(result),
        "rows_dropped": len(df) - len(result),
        "subset": subset or "all columns"
    }

# ===== RESHAPING OPERATIONS =====

@mcp.tool
async def pivot(
    dataset_name: str,
    values: str,
    index: List[str],
    columns: str,
    agg_func: str = "first",
    output_name: str = None,
    ctx: Context = None
) -> Dict[str, Any]:
    """
    Pivot dataset from long to wide format.
    
    Args:
        dataset_name: Input dataset name
        values: Column with values to pivot
        index: Columns to use as index
        columns: Column to pivot into new columns
        agg_func: Aggregation function (first, sum, mean, etc.)
        output_name: Name for the result dataset
    """
    if dataset_name not in datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found")
    
    df = datasets[dataset_name]
    result = df.pivot(
        values=values,
        index=index,
        columns=columns,
        aggregate_function=agg_func
    )
    
    output = output_name or f"{dataset_name}_pivot"
    datasets[output] = result
    
    return {
        "dataset": output,
        "shape_before": df.shape,
        "shape_after": result.shape,
        "new_columns": result.columns
    }

@mcp.tool
async def melt(
    dataset_name: str,
    id_vars: List[str],
    value_vars: Optional[List[str]] = None,
    variable_name: str = "variable",
    value_name: str = "value",
    output_name: str = None,
    ctx: Context = None
) -> Dict[str, Any]:
    """
    Unpivot dataset from wide to long format.
    
    Args:
        dataset_name: Input dataset name
        id_vars: Columns to use as ID variables
        value_vars: Columns to unpivot (None for all except id_vars)
        variable_name: Name for the variable column
        value_name: Name for the value column
        output_name: Name for the result dataset
    """
    if dataset_name not in datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found")
    
    df = datasets[dataset_name]
    result = df.melt(
        id_vars=id_vars,
        value_vars=value_vars,
        variable_name=variable_name,
        value_name=value_name
    )
    
    output = output_name or f"{dataset_name}_melt"
    datasets[output] = result
    
    return {
        "dataset": output,
        "shape_before": df.shape,
        "shape_after": result.shape,
        "id_vars": id_vars,
        "variable_name": variable_name,
        "value_name": value_name
    }

# ===== SQL INTERFACE =====

@mcp.tool
async def sql(
    query: str,
    output_name: Optional[str] = None,
    ctx: Context = None
) -> Dict[str, Any]:
    """
    Execute SQL query on loaded datasets.
    
    Args:
        query: SQL query (reference datasets by their names)
        output_name: Optional name to store the result
    """
    # Create SQL context with all datasets
    sql_ctx = pl.SQLContext()
    for name, df in datasets.items():
        sql_ctx.register(name, df)
    
    # Execute query
    result = sql_ctx.execute(query)
    
    # Convert LazyFrame to DataFrame if needed
    if isinstance(result, pl.LazyFrame):
        result = result.collect()
    
    # Store result if name provided
    if output_name:
        datasets[output_name] = result
    
    return {
        "rows": len(result),
        "columns": result.columns,
        "shape": result.shape,
        "saved_as": output_name,
        "preview": result.head(5).to_dicts()
    }

# ===== RESOURCES =====

@mcp.resource("datasets://list")
def list_datasets() -> Dict[str, Any]:
    """List all datasets currently in memory."""
    return {
        "datasets": {
            name: {
                "shape": df.shape,
                "columns": df.columns,
                "memory_mb": round(df.estimated_size() / 1024 / 1024, 2)
            }
            for name, df in datasets.items()
        }
    }

@mcp.resource("datasets://{name}/head")
def dataset_head(name: str, n: int = 5) -> Dict[str, Any]:
    """Get first n rows of a dataset."""
    if name not in datasets:
        return {"error": f"Dataset '{name}' not found"}
    
    df = datasets[name]
    return {
        "dataset": name,
        "rows": df.head(n).to_dicts(),
        "total_rows": len(df)
    }

@mcp.resource("datasets://{name}/schema")
def dataset_schema(name: str) -> Dict[str, Any]:
    """Get schema information for a dataset."""
    if name not in datasets:
        return {"error": f"Dataset '{name}' not found"}
    
    df = datasets[name]
    return {
        "dataset": name,
        "schema": {col: str(dtype) for col, dtype in df.schema.items()},
        "shape": df.shape
    }

@mcp.resource("datasets://{name}/info")
def dataset_info(name: str) -> Dict[str, Any]:
    """Get comprehensive information about a dataset."""
    if name not in datasets:
        return {"error": f"Dataset '{name}' not found"}
    
    df = datasets[name]
    
    # Get basic info
    info = {
        "name": name,
        "shape": df.shape,
        "columns": df.columns,
        "dtypes": {col: str(dtype) for col, dtype in df.schema.items()},
        "memory_mb": round(df.estimated_size() / 1024 / 1024, 2),
        "null_counts": {col: df[col].null_count() for col in df.columns}
    }
    
    # Add numeric column stats
    numeric_stats = {}
    for col, dtype in df.schema.items():
        if dtype in [pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Float32, pl.Float64]:
            numeric_stats[col] = {
                "mean": float(df[col].mean()) if df[col].mean() is not None else None,
                "std": float(df[col].std()) if df[col].std() is not None else None,
                "min": float(df[col].min()) if df[col].min() is not None else None,
                "max": float(df[col].max()) if df[col].max() is not None else None
            }
    
    info["numeric_stats"] = numeric_stats
    
    return info

if __name__ == "__main__":
    mcp.run()