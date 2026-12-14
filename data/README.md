# Local dataset

Download WELFake from the [original Kaggle dataset page](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification). Sign in if prompted, choose **Download**, extract the archive, and place `WELFake_Dataset.csv` in this directory. Alternatively, run `python -m ml.src.train --data "C:/path/to/WELFake_Dataset.csv"`.

The expected columns are `title`, `text`, and `label` (0 = fake, 1 = real). Training reports missing values, exact duplicate rows, empty article text, text lengths, and class balance. It does not silently remove duplicates so the baseline remains comparable; review data quality before interpreting scores. The dataset is intentionally not committed; check the license and terms before redistributing it.

