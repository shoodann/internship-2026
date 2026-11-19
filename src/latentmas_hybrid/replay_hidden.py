"""After inference, reconstruct sampled last-layer text-token states in bounded chunks; never rerun generation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .runtime import HF, MODEL_REVISION


def replay(root):
    from huggingface_hub import snapshot_download
    hf=HF(Path(snapshot_download('Qwen/Qwen3-4B',revision=MODEL_REVISION)),Path('external/LatentMAS').resolve())
    rows=[json.loads(x) for x in (root/'results.jsonl').read_text(encoding='utf-8').splitlines()]
    target=root/'text-hidden-offline'; target.mkdir(exist_ok=True)
    with torch.inference_mode():
        for index,row in enumerate(rows):
            if row['condition'] not in ('baseline','text_mas'): continue
            output=target/row['representation_file']
            if output.exists(): continue
            saved={}
            with np.load(root/'representations'/row['representation_file']) as sample:
                for agent in row['agents']:
                    positions=sample[agent['role']+'_positions']
                    prompt=hf.ids(agent['prompt'])
                    boundary=agent.get('thinking_generated_tokens',len(agent['output_ids']))
                    injected=agent.get('continuation_injected_ids',[])
                    full=prompt+agent['output_ids'][:boundary]+injected+agent['output_ids'][boundary:]
                    wanted={len(prompt)+int(v)+(len(injected) if int(v)>=boundary else 0):i for i,v in enumerate(positions)}
                    states=torch.empty((len(positions),hf.model.config.hidden_size),dtype=torch.float32)
                    past=None
                    for start in range(0,len(full),256):
                        ids=torch.tensor([full[start:start+256]],device='cuda:0')
                        result=hf.model.model(input_ids=ids,past_key_values=past,use_cache=True,return_dict=True)
                        past=result.past_key_values
                        for pos in wanted:
                            if start<=pos<start+ids.shape[1]:
                                states[wanted[pos]]=result.last_hidden_state[0,pos-start].float().cpu()
                        del result
                    saved[agent['role']+'_positions']=positions
                    saved[agent['role']+'_last_hidden']=states.numpy()
                    del past
            np.savez_compressed(output,**saved)
            print(f'{index+1}/{len(rows)} saved {output}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,required=True)
    replay(p.parse_args().input)
