# Data

The raw dataset is not committed to this repository.

The notebook downloads it automatically on first run. To download it manually:

1. Download the zip from https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand
2. Extract `SeoulBikeData.csv` into this `data/` folder.

The file is encoded in Latin-1 (the column names contain the `°` symbol), so read it with
`pd.read_csv(path, encoding='latin-1')`.

Source: Seoul Bike Sharing Demand, UCI Machine Learning Repository (CC BY 4.0).
