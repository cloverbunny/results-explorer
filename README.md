# results-explorer
Little app to explore handwritten results

What was built
app.py — single-file CLI with two commands:

python app.py process              # images in input/ → output/research_data.csv + graphs
python app.py process -i photos/   # custom input folder
python app.py process --csv-only   # skip graphs
python app.py graph output/research_data.csv  # re-graph from existing CSV

How it works:

Reads every .jpg/.png/.gif/.webp from the input/ folder
Sends each image to Claude Opus (vision API) with a prompt that extracts: date, mouse_name, weight, weight_unit, recorded_by
Saves all records to output/research_data.csv
Generates 3 matplotlib graphs in output/graphs/:
weight_over_time_all.png — all mice on one chart
weight_over_time_individual.png — one subplot per mouse
weight_distribution.png — box plot of distributions
Other files:

requirements.txt: anthropic, pandas, matplotlib
.gitignore: excludes output/ and input images from commits
input/.gitkeep: placeholder so the folder is tracked
README.md: full setup and usage docs
To use:

pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
# drop images into input/, then:
python app.py process


