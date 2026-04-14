import random
from collections import Counter
from urllib.parse import urlparse
import json
import os
import re

from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
NEWSROOM_RELEASE_DIR = os.path.join(SCRIPT_DIR, "..", "datasets", "newsroom", "release") 
NEWSROOM_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "..", "datasets", "newsroom")  
urls_counts = {}
months_count = {}

classes = {
    'www.nytimes.com': 0,
    'www.washingtonpost.com': 1,
    'www.foxnews.com': 2
}

combined_years = {
    '2009': '2009',
    '2010': '2010',
    '2011': '2011',
    '2012': '2012',
    '2013': '2013',
    '2014': '2014',
    '2015': '2015',
    '2016': '2016',
}

def get_year_month(date_str):
    return f"{date_str[:4]}_{date_str[4:6]}"  # Extract year and month as 'YYYY_MM'

def process_file(file, split):
    infile = open(file, 'r')
    count_total = 0
    count_filtered = 0
    summarization_rows_per_month = {}
    classification_rows_per_month_and_class = {}
    for line in tqdm(infile.readlines()):
        jsonline = json.loads(line)
        url = jsonline['url']
        o = urlparse(url)
        url_cleaned = o.netloc
        text = jsonline['text']
        summary = jsonline['summary']
        date = jsonline['date']
        year_month = get_year_month(date)
        year = date[:4]

        count_total += 1
        if year not in url:
            count_filtered += 1
            continue

        # find mentions of years in the summary
        years_mentioned = re.findall('[ .,\/]\d{4}[ .,\/]', summary) + re.findall('[ .,\/]\d{4}[ .,\/]', text)
        if len(years_mentioned) > 0:
            years_mentioned = [x.replace(".", "").replace("/", "").replace(",", "") for x in years_mentioned]
            valid_years = [x for x in years_mentioned if int(x) > int(year) and int(year) <= 2016]
            if len(valid_years) > 0:
                continue

        if int(year) < 2009:
            continue

        if year_month not in months_count:
            months_count[year_month] = 0
        months_count[year_month] += 1

        if url_cleaned not in urls_counts:
            urls_counts[url_cleaned] = 0
        urls_counts[url_cleaned] += 1

        if year_month not in summarization_rows_per_month:
            summarization_rows_per_month[year_month] = []
            classification_rows_per_month_and_class[f"{year_month}_0"] = []
            classification_rows_per_month_and_class[f"{year_month}_1"] = []
            classification_rows_per_month_and_class[f"{year_month}_2"] = []

        summarization_rows_per_month[year_month].append(
            {"year_month": year_month, "score": 0, "text": text, "summary": summary, "label": 0}
        )

        if url_cleaned in classes.keys():
            cls = classes[url_cleaned]
            classification_rows_per_month_and_class[f"{year_month}_{cls}"].append(
                {"year_month": year_month, "score": 0, "text": text, "label": classes[url_cleaned]}
            )

    print(urls_counts)
    print(months_count)

    # summarization
    if True:
        summarization_min_count = min([len(summarization_rows_per_month[str(year_month)]) for year_month in months_count.keys()])
        print(f" * min count: {summarization_min_count}")
        for year_month in months_count.keys():
            name = f'{year_month}.jsonl'
            if split == 'train':
                name = 'indivs/' + name
            file_path = os.path.join(NEWSROOM_OUTPUT_DIR, "summarization", split, name)
            directory = os.path.dirname(file_path)
            if not os.path.exists(directory):
                os.makedirs(directory)

            with open(file_path, 'w') as outfile:
                for row in summarization_rows_per_month[year_month][:summarization_min_count]:
                    outfile.write(json.dumps(row) + "\n")

    if True:
        summarization_min_count = min([len(summarization_rows_per_month[str(year_month)]) for year_month in months_count.keys()])
        print(f" * min count: {summarization_min_count}")
        for year_month in months_count.keys():
            name = f'{year_month}.{split}.txt.jsonl'
            if split == 'train':
                name = 'indivs/' + name

            file_path = os.path.join(NEWSROOM_OUTPUT_DIR, "newsroom_dapt", split, name)

            directory = os.path.dirname(file_path)
            if not os.path.exists(directory):
                os.makedirs(directory)

            with open(file_path, 'w') as outfile:
                for row in summarization_rows_per_month[year_month][:summarization_min_count]:
                    outfile.write(row['text'] + "\n")

    # source classification
    if True:
        print(classification_rows_per_month_and_class.keys())
        print([len(classification_rows_per_month_and_class[f"{year_month}_0"]) for year_month in months_count.keys()])
        print([len(classification_rows_per_month_and_class[f"{year_month}_1"]) for year_month in months_count.keys()])
        print([len(classification_rows_per_month_and_class[f"{year_month}_2"]) for year_month in months_count.keys()])

        classification_min_count_across_months_and_cats = min(
            [len(classification_rows_per_month_and_class[f"{year_month}_0"]) for year_month in months_count.keys()] +
            [len(classification_rows_per_month_and_class[f"{year_month}_1"]) for year_month in months_count.keys()] +
            [len(classification_rows_per_month_and_class[f"{year_month}_2"]) for year_month in months_count.keys()]
        )

        print(f" * min count: {classification_min_count_across_months_and_cats}")
        for year_month in months_count.keys():
            name = f'{year_month}.{split}.forlabels.scores.jsonl'
            if split == 'train':
                name = 'indivs/' + name

            file_path = os.path.join(NEWSROOM_OUTPUT_DIR, "newsroom_source_classification", split, name)

            directory = os.path.dirname(file_path)
            if not os.path.exists(directory):
                os.makedirs(directory)
            
            with open(file_path, 'w') as outfile:
                rows = classification_rows_per_month_and_class[f"{year_month}_0"][:classification_min_count_across_months_and_cats]
                rows += classification_rows_per_month_and_class[f"{year_month}_1"][:classification_min_count_across_months_and_cats]
                rows += classification_rows_per_month_and_class[f"{year_month}_2"][:classification_min_count_across_months_and_cats]
                random.shuffle(rows)
                for row in rows:
                    outfile.write(json.dumps(row) + "\n")


for split in ("dev", "test", "train"):
    process_file(os.path.join(NEWSROOM_RELEASE_DIR, f"{split}.jsonl"), split)

