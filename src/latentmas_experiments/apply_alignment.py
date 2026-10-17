"""Apply a saved alignment matrix to a harder prompt and compare raw, aligned, and input representations statistically."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from latentmas_experiments.artifacts import write_csv
from latentmas_experiments.inspect_model import select_device


def tensor_stats(name: str, tensor: torch.Tensor) -> dict:
    values = tensor.detach().float().cpu()
    return {
        "representation": name,
        "mean": values.mean().item(),
        "std": values.std(unbiased=False).item(),
        "variance": values.var(unbiased=False).item(),
        "min": values.min().item(),
        "max": values.max().item(),
        "abs_mean": values.abs().mean().item(),
        "l2_norm": values.norm().item(),
    }


def distribution_distance(left: torch.Tensor, right: torch.Tensor) -> float:
    left_sorted = left.detach().float().cpu().flatten().sort().values
    right_sorted = right.detach().float().cpu().flatten().sort().values
    return (left_sorted - right_sorted).abs().mean().item()


def histogram_rows(name: str, tensor: torch.Tensor, bins: int = 64) -> list[dict]:
    values = tensor.detach().float().cpu().numpy().ravel()
    low, high = np.quantile(values, [0.01, 0.99])
    clipped = values[(values >= low) & (values <= high)]
    density, edges = np.histogram(clipped, bins=bins, range=(low, high), density=True)
    return [{
        "representation": name,
        "bin_center": float((edges[index] + edges[index + 1]) / 2),
        "density": float(density[index]),
        "range_low": float(low),
        "range_high": float(high),
    } for index in range(bins)]


def write_visualization(path: Path, summary: list[dict], histograms: list[dict]) -> None:
    payload = json.dumps({"summary": summary, "histograms": histograms}, ensure_ascii=False)
    template = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Alignment distribution comparison</title>
<script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>
<style>
:root{color-scheme:light dark;--bg:Canvas;--fg:CanvasText;--muted:GrayText;--border:color-mix(in srgb,CanvasText 22%,transparent);--a:#d97706;--b:#2563eb;--c:#059669}body{font:14px system-ui,sans-serif;background:var(--bg);color:var(--fg);margin:0;padding:28px}main{max-width:1120px;margin:auto}h1{font-size:22px;font-weight:600;margin:0 0 8px}.note{color:var(--muted);margin-bottom:24px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:22px}.panel h2{font-size:15px;font-weight:600;margin:0 0 4px}.metric{color:var(--muted);font-variant-numeric:tabular-nums;margin-bottom:8px}svg{display:block;width:100%;height:auto}.axis text,.label{fill:var(--fg);font-size:12px}.axis path,.axis line,.frame{stroke:var(--border)}.bar-title{font-size:15px;font-weight:600;margin-top:26px}</style>
</head><body><main><h1>Raw hidden state → aligned state → input embedding</h1><div class="note">Each density panel uses its own middle-98% x-range; the lower chart compares standard deviations on one logarithmic axis.</div><div id="plots" class="grid"></div><div class="bar-title">Dispersion on a shared logarithmic scale</div><div id="bars"></div></main>
<script>const payload=__PAYLOAD__;const order=['raw_hidden_state','aligned_hidden_state','input_embedding'];const labels={raw_hidden_state:'Raw hidden state',aligned_hidden_state:'Aligned hidden state',input_embedding:'Input embedding'};const colors=['var(--a)','var(--b)','var(--c)'];const summary=new Map(payload.summary.map(d=>[d.representation,d]));function plot(host,name,color){const data=payload.histograms.filter(d=>d.representation===name),w=Math.max(290,host.clientWidth),h=260,m={t:18,r:16,b:46,l:58};const svg=d3.select(host).append('svg').attr('viewBox',`0 0 ${w} ${h}`).attr('role','img').attr('aria-label',`${labels[name]} density`);const x=d3.scaleLinear().domain(d3.extent(data,d=>d.bin_center)).nice().range([m.l,w-m.r]);const y=d3.scaleLinear().domain([0,d3.max(data,d=>d.density)*1.08]).range([h-m.b,m.t]);svg.append('rect').attr('class','frame').attr('x',m.l).attr('y',m.t).attr('width',w-m.l-m.r).attr('height',h-m.t-m.b).attr('fill','none');svg.append('path').datum(data).attr('d',d3.area().x(d=>x(d.bin_center)).y0(y(0)).y1(d=>y(d.density)).curve(d3.curveBasis)).attr('fill',color).attr('opacity',.18);svg.append('path').datum(data).attr('d',d3.line().x(d=>x(d.bin_center)).y(d=>y(d.density)).curve(d3.curveBasis)).attr('fill','none').attr('stroke',color).attr('stroke-width',2.5);svg.append('g').attr('class','axis').attr('transform',`translate(0,${h-m.b})`).call(d3.axisBottom(x).ticks(4));svg.append('g').attr('class','axis').attr('transform',`translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4));svg.append('text').attr('class','label').attr('x',(m.l+w-m.r)/2).attr('y',h-8).attr('text-anchor','middle').text('Activation value');svg.append('text').attr('class','label').attr('transform',`translate(14 ${(m.t+h-m.b)/2}) rotate(-90)`).attr('text-anchor','middle').text('Density')}
const plots=document.getElementById('plots');order.forEach((name,i)=>{const panel=document.createElement('section');panel.className='panel';const s=summary.get(name);panel.innerHTML=`<h2>${labels[name]}</h2><div class="metric">mean ${s.mean.toExponential(3)} · std ${s.std.toExponential(3)} · variance ${s.variance.toExponential(3)}</div>`;plots.appendChild(panel);plot(panel,name,colors[i])});
const host=document.getElementById('bars'),w=Math.max(320,host.clientWidth),h=210,m={t:18,r:90,b:45,l:150};const svg=d3.select(host).append('svg').attr('viewBox',`0 0 ${w} ${h}`).attr('role','img').attr('aria-label','Standard deviation comparison');const values=order.map(name=>({name,value:summary.get(name).std}));const min=d3.min(values,d=>d.value)/2,max=d3.max(values,d=>d.value)*2;const x=d3.scaleLog().domain([min,max]).range([m.l,w-m.r]);const y=d3.scaleBand().domain(order).range([m.t,h-m.b]).padding(.35);svg.append('g').attr('class','axis').attr('transform',`translate(0,${h-m.b})`).call(d3.axisBottom(x).ticks(5,'.2~g'));svg.append('g').attr('class','axis').attr('transform',`translate(${m.l},0)`).call(d3.axisLeft(y).tickFormat(d=>labels[d]).tickSize(0)).call(g=>g.select('.domain').remove());svg.selectAll('rect.mark').data(values).join('rect').attr('x',x(min)).attr('y',d=>y(d.name)).attr('width',d=>x(d.value)-x(min)).attr('height',y.bandwidth()).attr('fill',(d,i)=>colors[i]);svg.selectAll('text.value').data(values).join('text').attr('class','label').attr('x',d=>x(d.value)+7).attr('y',d=>y(d.name)+y.bandwidth()/2+4).text(d=>d.value.toExponential(3));</script></body></html>"""
    path.write_text(template.replace("__PAYLOAD__", payload), encoding="utf-8")


def apply_alignment(model_id: str, prompt: str, backend: str, alignment_path: Path, output_dir: Path) -> None:
    print(f"[1/6] Loading alignment matrix: {alignment_path.resolve()}")
    artifact = torch.load(alignment_path, map_location="cpu", weights_only=True)
    alignment = artifact["alignment_matrix"].float()

    print(f"[2/6] Loading local model: {model_id}")
    device = select_device(backend)
    dtype = torch.float16 if backend == "directml" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device).eval()

    print("[3/6] Running the harder prompt")
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        input_embeddings = model.get_input_embeddings()(inputs["input_ids"])
        outputs = model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
        raw_hidden = outputs.hidden_states[-1]
        aligned_hidden = raw_hidden.float() @ alignment.to(device)

    print("[4/6] Comparing distributions")
    representations = {
        "raw_hidden_state": raw_hidden,
        "aligned_hidden_state": aligned_hidden,
        "input_embedding": input_embeddings,
    }
    summary = [tensor_stats(name, tensor) for name, tensor in representations.items()]
    aligned_distance = distribution_distance(aligned_hidden, input_embeddings)
    raw_distance = distribution_distance(raw_hidden, input_embeddings)
    for row in summary:
        row["distance_to_input_distribution"] = 0.0 if row["representation"] == "input_embedding" else (
            aligned_distance if row["representation"] == "aligned_hidden_state" else raw_distance
        )
    histograms = [row for name, tensor in representations.items() for row in histogram_rows(name, tensor)]

    print("[5/6] Writing CSV files and visualization")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "representation_summary.csv", summary)
    write_csv(output_dir / "distribution_histogram.csv", histograms)
    write_csv(output_dir / "run_metadata.csv", [{
        "model": model_id,
        "backend": backend,
        "prompt": prompt,
        "token_count": inputs["input_ids"].shape[1],
        "alignment_matrix": str(alignment_path.resolve()),
        "beta": artifact.get("effective_beta", artifact["beta"]),
        "base_beta": artifact.get("base_beta", artifact["beta"]),
        "ridge_lambda": artifact["ridge_lambda"],
    }])
    write_visualization(output_dir / "distribution_comparison.html", summary, histograms)

    print(f"[6/6] Results saved: {output_dir.resolve()}")
    print(f"Visualization: {(output_dir / 'distribution_comparison.html').resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--backend", choices=("directml", "cpu"), default="directml")
    parser.add_argument("--alignment", default="experiments/qwen3-0.6b/alignment-001/alignment_matrix.pt")
    parser.add_argument("--output", default="experiments/qwen3-0.6b/alignment-application-001")
    parser.add_argument(
        "--prompt",
        default="Find the smallest positive integer n such that n leaves remainder 2 when divided by 5, remainder 3 when divided by 7, and is divisible by 9. Explain your reasoning.",
    )
    args = parser.parse_args()
    apply_alignment(args.model, args.prompt, args.backend, Path(args.alignment), Path(args.output))


if __name__ == "__main__":
    main()
