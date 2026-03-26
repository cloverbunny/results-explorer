
"""
results-explorer: Convert handwritten research data images to CSV and generate graphs.
 
Usage:
  python app.py process              # process images in ./input, output to ./output
  python app.py process -i photos/   # custom input folder
  python app.py graph output/research_data.csv  # graph from existing CSV
"""
 
import argparse
import base64
import json
import re
import sys
from pathlib import Path
 
import anthropic
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
 
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
 
EXTRACTION_PROMPT = """Analyze this handwritten research data image and extract every record visible.
 
For each record extract these fields:
- date: the date (convert to YYYY-MM-DD if possible, otherwise keep as written)
- mouse_name: the mouse identifier or name
- weight: numeric weight value only (no units)
- weight_unit: unit of weight (e.g. g, kg) — default to "g" if not specified
- recorded_by: initials or name of the person who recorded the data
 
Return ONLY a JSON array of objects — no explanation, no markdown fences.
Use null for any field that is not clearly readable.
 
Example:
[
  {"date": "2024-01-15", "mouse_name": "M001", "weight": 25.3, "weight_unit": "g", "recorded_by": "JD"},
  {"date": "2024-01-16", "mouse_name": "M002", "weight": 22.1, "weight_unit": "g", "recorded_by": "AB"}
]"""
 
 
def encode_image(path: Path) -> tuple[str, str]:
    media_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    media_type = media_types.get(path.suffix.lower(), "image/jpeg")
    data = base64.standard_b64encode(path.read_bytes()).decode("utf-8")
    return data, media_type
 
 
def extract_records(client: anthropic.Anthropic, image_path: Path) -> list[dict]:
    data, media_type = encode_image(image_path)
 
    message = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": media_type, "data": data},
                    },
                    {"type": "text", "text": EXTRACTION_PROMPT},
                ],
            }
        ],
    )
 
    raw = message.content[0].text.strip()
 
    # Strip markdown code fences if present
    raw = re.sub(r"^```[a-z]*\n?", "", raw)
    raw = re.sub(r"\n?```$", "", raw)
 
    try:
        records = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            try:
                records = json.loads(match.group())
            except json.JSONDecodeError:
                print(f"  Warning: could not parse response for {image_path.name}")
                return []
        else:
            print(f"  Warning: no JSON array found in response for {image_path.name}")
            return []
 
    if not isinstance(records, list):
        return []
 
    for r in records:
        r["source_file"] = image_path.name
 
    return records
 
 
def process_images(input_dir: Path, output_dir: Path, csv_only: bool = False) -> pd.DataFrame:
    images = sorted(f for f in input_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)
 
    if not images:
        print(f"No images found in {input_dir}/")
        print("Supported formats: " + ", ".join(sorted(IMAGE_EXTENSIONS)))
        return pd.DataFrame()
 
    print(f"Found {len(images)} image(s) to process...\n")
    client = anthropic.Anthropic()
 
    all_records: list[dict] = []
    for i, img in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {img.name}")
        records = extract_records(client, img)
        print(f"  -> {len(records)} record(s) extracted")
        all_records.extend(records)
 
    if not all_records:
        print("\nNo records could be extracted.")
        return pd.DataFrame()
 
    df = pd.DataFrame(all_records)
 
    # Ensure all expected columns exist
    for col in ["date", "mouse_name", "weight", "weight_unit", "recorded_by", "source_file"]:
        if col not in df.columns:
            df[col] = None
 
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
    df = df.sort_values(["mouse_name", "date"]).reset_index(drop=True)
 
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "research_data.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved {len(df)} records to {csv_path}")
 
    if not csv_only:
        generate_graphs(df, output_dir / "graphs")
 
    return df
 
 
def generate_graphs(df: pd.DataFrame, graphs_dir: Path) -> None:
    plot_df = df.dropna(subset=["date", "weight"]).copy()
    plot_df["weight"] = pd.to_numeric(plot_df["weight"], errors="coerce")
    plot_df = plot_df.dropna(subset=["weight"])
 
    if plot_df.empty:
        print("No valid date/weight data available for graphing.")
        return
 
    graphs_dir.mkdir(parents=True, exist_ok=True)
    mice = sorted(plot_df["mouse_name"].dropna().unique())
 
    # ── Graph 1: All mice on one chart ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    for mouse in mice:
        d = plot_df[plot_df["mouse_name"] == mouse].sort_values("date")
        ax.plot(d["date"], d["weight"], marker="o", label=str(mouse))
 
    ax.set_title("Weight Over Time — All Mice")
    ax.set_xlabel("Date")
    ax.set_ylabel("Weight (g)")
    ax.legend(title="Mouse", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    plt.tight_layout()
    _save(fig, graphs_dir / "weight_over_time_all.png")
 
    # ── Graph 2: Individual subplots ─────────────────────────────────────────
    if len(mice) > 1:
        cols = min(3, len(mice))
        rows = (len(mice) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)
 
        for idx, mouse in enumerate(mice):
            r, c = divmod(idx, cols)
            ax = axes[r][c]
            d = plot_df[plot_df["mouse_name"] == mouse].sort_values("date")
            ax.plot(d["date"], d["weight"], marker="o", color="steelblue")
            ax.set_title(f"Mouse: {mouse}")
            ax.set_xlabel("Date")
            ax.set_ylabel("Weight (g)")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
            fig.autofmt_xdate()
 
        for idx in range(len(mice), rows * cols):
            r, c = divmod(idx, cols)
            axes[r][c].set_visible(False)
 
        fig.suptitle("Individual Mouse Weights Over Time", fontsize=14)
        plt.tight_layout()
        _save(fig, graphs_dir / "weight_over_time_individual.png")
 
    # ── Graph 3: Box plot of weight distribution ─────────────────────────────
    if len(mice) > 1:
        fig, ax = plt.subplots(figsize=(max(6, len(mice) * 1.5), 5))
        ax.boxplot(
            [plot_df[plot_df["mouse_name"] == m]["weight"].values for m in mice],
            labels=mice,
        )
        ax.set_title("Weight Distribution by Mouse")
        ax.set_xlabel("Mouse")
        ax.set_ylabel("Weight (g)")
        plt.tight_layout()
        _save(fig, graphs_dir / "weight_distribution.png")
 
    print(f"\nGraphs saved to {graphs_dir}/")
 
 
def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")
 
 
def load_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
    return df
 
 
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert handwritten research images → CSV → graphs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="cmd", metavar="COMMAND")
 
    # ── process ──────────────────────────────────────────────────────────────
    p = sub.add_parser("process", help="Process images and produce CSV + graphs")
    p.add_argument(
        "-i", "--input", type=Path, default=Path("input"),
        metavar="DIR", help="Folder containing images (default: input/)",
    )
    p.add_argument(
        "-o", "--output", type=Path, default=Path("output"),
        metavar="DIR", help="Output folder for CSV and graphs (default: output/)",
    )
    p.add_argument(
        "--csv-only", action="store_true", help="Skip graph generation",
    )
 
    # ── graph ─────────────────────────────────────────────────────────────────
    g = sub.add_parser("graph", help="Generate graphs from an existing CSV")
    g.add_argument("csv", type=Path, help="Path to CSV file")
    g.add_argument(
        "-o", "--output", type=Path, default=Path("output"),
        metavar="DIR", help="Output folder for graphs (default: output/)",
    )
 
    args = parser.parse_args()
 
    if args.cmd == "process":
        if not args.input.exists():
            args.input.mkdir(parents=True)
            print(f"Created {args.input}/ — add your handwritten data images and run again.")
            sys.exit(0)
        process_images(args.input, args.output, csv_only=args.csv_only)
 
    elif args.cmd == "graph":
        if not args.csv.exists():
            print(f"Error: CSV file not found: {args.csv}")
            sys.exit(1)
        generate_graphs(load_csv(args.csv), args.output / "graphs")
 
    else:
        parser.print_help()
 
 
if __name__ == "__main__":
    main()