import csv

def parse_csv_column(csv_text, column_idx):
    # TODO: Extract values of a specific column by index
    lines = csv_text.strip().split('\n')
    reader = csv.reader(lines)
    return [row[column_idx] for row in reader if row]

if __name__ == "__main__":
    csv_data = "name,age\nAlice,20\nBob,25"
    ages = parse_csv_column(csv_data, 1)
    assert ages == ["age", "20", "25"]
    print("CSV Parse Exercise Pass!")
