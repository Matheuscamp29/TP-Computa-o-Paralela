import gzip

NLINHAS = 2000000
with gzip.open("HIGGS.csv.gz", "rt") as f, open("higgs.csv", "w") as out:
    for i, linha in enumerate(f):
        if i >= NLINHAS:
            break
        out.write(linha.split(",", 1)[1])  # descarta a 1ª coluna (classe)