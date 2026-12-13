"""Read a collected glyph PNG and run the trained classifier, without SPI."""
import argparse
import json
import time

from PIL import Image

from .model import Classifier


def main():
    p=argparse.ArgumentParser()
    p.add_argument('image')
    p.add_argument('--checkpoint',default='models/experiments/personalized_v5/classifier.pt')
    p.add_argument('--calibration',default='models/experiments/personalized_v5/calibration.json')
    p.add_argument('--device',default='cpu')
    p.add_argument('--threads',type=int,default=2)
    args=p.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    classifier=Classifier(args.checkpoint,args.calibration,args.device)
    with Image.open(args.image) as image:
        if image.size!=(224,224):p.error('Use a 224x224 glyph from the collector, not an unprocessed camera image')
        start=time.perf_counter()
        result=classifier.predict(image)
    result['latency_ms']=(time.perf_counter()-start)*1000
    result['command_candidate']=result['label'] if result['accepted'] else None
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
