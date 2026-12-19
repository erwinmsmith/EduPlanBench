import csv
import io
from zipfile import ZipFile

z = ZipFile("db.zip")
root = z.namelist()[0]


def read(p):
    return z.read(root + p).decode("utf8", errors="replace")


def rows():
    return list(csv.DictReader(io.StringIO(read("all_submissions_consolidated.csv"))))
