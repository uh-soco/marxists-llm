import random
import csv
import os
import sys

import transformers
import torch

from transformers import pipeline

PATH = os.environ.get("PATH", "./")

models = open("causal.txt").read().splitlines()

try:
    model_index = int( sys.argv[1] )
    models = [ models[ model_index ] ]

out = csv.writer( open("causal.csv", "w") )
out.writerow(  ["model", "prompt", "output"] )

prompts = open("prompts.txt").readlines()

for model_name in models:

    for prompt in prompts:

        transformers.enable_full_determinism( 0 )

        generator = pipeline('text-generation', model = f"{PATH}/models/{model_name.replace('/', '_')}-finetuned-causal/")

        for i in range( 10 ):
            text = generator( prompt )
            out.writerow(  [model_name, prompt.strip(), text[0]['generated_text'].replace('\n', ' ').strip() ] )
