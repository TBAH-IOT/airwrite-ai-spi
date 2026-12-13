"""Download the original public Kaggle ZIP, version 5; no API key is needed.
The prepared 5000-image subset is already included in this project's delivery.
"""
import argparse
import urllib.request
import zipfile
from pathlib import Path

URL='https://www.kaggle.com/api/v1/datasets/download/sachinpatel21/az-handwritten-alphabets-in-csv-format?datasetVersionNumber=5'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',default='work/downloads/kaggle-az-v5.zip')
    a=p.parse_args()
    path=Path(a.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file() and zipfile.is_zipfile(path):
        print('Existing valid ZIP:',path)
        return
    request=urllib.request.Request(URL,headers={'User-Agent':'AirwriteDatasetBuilder/0.2'})
    count=0
    with urllib.request.urlopen(request,timeout=60) as response,path.open('wb') as stream:
        if 'zip' not in response.headers.get('Content-Type',''):
            raise ValueError('Download did not return a ZIP; inspect the public Kaggle endpoint')
        while True:
            block=response.read(1024*1024)
            if not block: break
            stream.write(block)
            count+=len(block)
            if count%(32*1024*1024)<len(block): print('Downloaded MiB:',count//1024//1024,flush=True)
    if not zipfile.is_zipfile(path): raise ValueError('Incomplete/invalid ZIP')
    print('Saved:',path)


if __name__=='__main__': main()
