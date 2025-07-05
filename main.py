import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import csv
import os
from typing import List
import numpy as np
from scipy.special import softmax

from transformers import modeling_utils
if not hasattr(modeling_utils, "ALL_PARALLEL_STYLES") or modeling_utils.ALL_PARALLEL_STYLES is None:
    modeling_utils.ALL_PARALLEL_STYLES = ["tp","none","colwise","rowwise","local_colwise","local_rowwise","gather"]


from transformers import StoppingCriteria, StoppingCriteriaList
class StopOnTokens(StoppingCriteria):
    def __init__(self, stop_ids):
        self.stop_ids = stop_ids

    def __call__(self, input_ids, scores, **kwargs):
        return any(input_ids[0, -1] == stop_id for stop_id in self.stop_ids)

# --- Configuration ---
CLS = [
    # "Browsing","Streaming","VoIP","filetransfer","Chat","Email",
    "VPN-filetransfer","VPN-VoIP","VPN-traP2P","VPN-Chat","VPN-Email","VPN-Streaming","VPN-Browsing"]

SYSTEM_MSG = ("You are an expert in encrypted traffic analysis. Given a flow summary, estimate the probability (0-1) that it belongs to each application class." "Return probabilities only.")

FEW_SHOT = (
    "### EXAMPLE 1\n"
    "Protocol: TCP, Dest-Port: 80, Duration: 4.7 s"
    "Answer: [1,0,0,0,0,0,0]"
    "###\n"
    "### EXAMPLE 2\n"
    "Protocol: UDP, Dest-Port: 1935, Duration: 12.4 s"
    "Answer: [0,0.05,0,0,0,0.7,0.15]"
    "###\n"
)

TEMPLATE_EN = """### TASK
You will output **one single-line JSON array** of {n_cls} probabilities for the application classes listed below.
APPLICATION CLASSES (keep order): {cls}
[BACKGROUND INFORMATION]
    Browsing: HTTPS traffic from general web Browse, which can sometimes co-exist with other activities.
    Email: Generated using a Thunderbird client with SMTP/S, POP3/SSL, and IMAP/SSL protocols.
    Chat: Instant messaging from Facebook Chat, Hangouts Chat, Skype Chat, ICQ, and AIM.
    Streaming: Multimedia streaming from Youtube (HTML5/Flash) and Vimeo services.
    filetransfer: File sending/receiving from Skype File Transfer, SFTP, and FTPS.
    VoIP: Voice calls from Facebook Calls, Hangouts Calls, and Skype Calls.
    traP2P: File sharing using BitTorrent clients like uTorrent and Transmission.
    VPN-: All 'VPN-' prefixed traffic is the corresponding regular traffic tunneled through an external OpenVPN (UDP mode) service.

FLOW DETAILS
Protocol: {proto}, Dest-Port: {dport}, Duration: {duration:.2f} s
Flow-Pkts/s: {flowPktsPerSecond:.2f}, Flow-Bytes/s: {flowBytesPerSecond:.2f}
Stat-FIAT (ms): total={total_fiat:.1f},min={min_fiat:.1f},max={max_fiat:.1f},std={std_fiat:.1f}
Stat-BIAT (ms): total={total_biat:.1f},min={min_biat:.1f},max={max_biat:.1f},std={std_biat:.1f}
Flow-IAT (ms): min={min_flowiat:.1f},max={max_flowiat:.1f},std={std_flowiat:.1f}
Active-Time (ms): min={min_active:.1f},max={max_active:.1f},std={std_active:.1f}
Idle-Time (ms): min={min_idle:.1f},max={max_idle:.1f},std={std_idle:.1f}
Pkt-Size-Avg: {average_pkt_size:.1f} B, Burstiness-Rate: {burstiness_rate:.2f}, Cov-IAT: {cov_iat:.3f}, Active/Idle-Ratio: {active_idle_ratio:.2f}

#### STEP 1 (Initial classification — ignore ground truth)
Based solely on the provided flow summary, determine the most likely application class or classes for this flow. If multiple classes appear plausible, briefly list all plausible classes. Do not reference the ground-truth label in this step.

#### STEP 2 (Adjust)
Ground-truth Label: {true_label}
The Label is not necessarily the only classification. You can continue to adjust the probability distribution based on the first step. Now adjust the probability distribution:
* If no other class is plausible, output probability 1 for the Ground-truth Label and 0 for every other class. 
* Otherwise distribute probability mass across the classes you believe plausible.
* The sum of all probabilities CANNOT be 0.

**Final instruction:** Output only the single-line JSON array of {n_cls} probabilities, no explanation, no code-block.
"""
# * The sum of all probabilities MUST be 1.

# --- Models and Temperatures ---
MODEL_NAMES = [
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-8B-FP8",
]
TEMPERATURES = [0.1, 0.2, 0.5, 0.7, 1.0]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
_MODEL_CACHE = {}

# --- Helper: build prompt for a row ---
def build_messages(row):
    vals = {}
    for k in row:
        try:
            vals[k] = float(row[k])
        except Exception:
            vals[k] = row[k]
    vals['true_label'] = row.get('label', '')
    vals['cls'] = str(CLS)
    user_content = FEW_SHOT + TEMPLATE_EN.format(n_cls=len(CLS), **vals)
    return [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": user_content},
    ]

# --- Robust JSON parsing and normalization ---
def parse_probs(text: str) -> List[float]:
    """
    Parse the response text and return a probability list of length len(CLS).
    Accepts:
      • pure JSON array
      • JSON object mapping class name → prob
      • string with comma separated floats
    If length mismatch, will pad with zeros or truncate, then renormalise.
    Raises ValueError only if no numeric sequence found.
    """
    import re, json
    K = len(CLS)

    # 1) Try to parse JSON array directly
    try:
        arr = json.loads(text)
        if isinstance(arr, list) and all(isinstance(x, (int, float)) for x in arr):
            pass  # proceed to post processing
        elif isinstance(arr, dict):
            arr = [float(arr.get(c, 0.0)) for c in CLS]
        else:
            raise Exception
    except Exception:
        # 2) fallback: extract bracketed list like [0.1,0.2,...]
        m = re.search(r'\[[\d\.\-eE,\s]+\]', text)
        if m:
            arr = json.loads(m.group(0))
        else:
            # 3) fallback: any floating numbers separated by , or space
            nums = re.findall(r'-?\d+\.\d+|-?\d+', text)
            if len(nums) >= K:
                arr = [float(x) for x in nums[:K]]
            else:
                raise ValueError("No valid probability list detected")

    # convert and fix length
    arr = [max(0.0, float(x)) for x in arr]
    if len(arr) < K:
        arr += [0.0] * (K - len(arr))
    elif len(arr) > K:
        arr = arr[:K]

    # normalise
    s = sum(arr)
    arr = [x / s for x in arr] if s else [1.0 / K] * K
    return arr
# --- Direct local inference helper ---
def _get_model(model_name):
    if model_name not in _MODEL_CACHE:
        # --- load tokenizer & model ---
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16,       # save VRAM
            device_map="cuda" # load directly onto GPU if available
        )

        model.eval()
        _MODEL_CACHE[model_name] = (tokenizer, model)
    return _MODEL_CACHE[model_name]

def query_once(tokenizer, model, model_name, temperature, messages, true_label):
    stop_token_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id else []
    if "Qwen3" in model_name:
        input_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt",enable_thinking=False
        ).to(DEVICE)
    else:
        input_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(DEVICE)

    gen_out = model.generate(
        input_ids=input_ids,
        max_new_tokens=256,
        stopping_criteria=StoppingCriteriaList([StopOnTokens(stop_token_ids)]),
        do_sample=True,
        temperature=temperature,
        pad_token_id=tokenizer.eos_token_id
    )

    new_tokens = gen_out[0][input_ids.shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    print(f"--- Prompt to {model_name} @ temp={temperature} ---")
    print(f"--- Response from {model_name} ---\n{response}")
    print(f"=== True label: {true_label} ===")
    return parse_probs(response)

def main():
    data_path = os.path.join('data', 'ISCXVPN2016', '1000')
    flows_path = os.path.join(data_path, "train.csv")
    out_path = os.path.join(data_path, "soft_labels.csv")

    with open(flows_path, newline='') as f:
        reader = csv.DictReader(f)
        flows = list(reader)

    all_msgs = [build_messages(row) for row in flows]

    collected = [[] for _ in flows]

    for mname in MODEL_NAMES:
        tok, mdl = _get_model(mname)          # load single model
        model_rows = []                       # store average over temperatures for this model

        for idx, msgs in enumerate(all_msgs):
            gt = flows[idx].get("label", "N/A")
            temp_probs = []
            for temp in TEMPERATURES:
                probs = query_once(tok, mdl, mname, temp, msgs, gt)
                temp_probs.append(probs)
                collected[idx].append(probs)   # keep for final average

            # average across temperatures for this model
            avg_t = [sum(p[i] for p in temp_probs)/len(temp_probs) for i in range(len(CLS))]
            model_rows.append(avg_t)

        # --- write per‑model csv checkpoint ---
        model_tag = mname.replace("/", "_").replace("-", "_")
        ckpt_path = out_path.replace(".csv", f"_{model_tag}.csv")
        with open(ckpt_path, "w", newline="") as f_ck:
            w = csv.writer(f_ck)
            header = ["_id"] + CLS            # assumes column named 'flow_id' exists
            w.writerow(header)


            for flow_row, probs in zip(flows, model_rows):
                fid = flow_row["_id"]           # primary key from original CSV
                w.writerow([fid] + [f"{x:.6f}" for x in probs])
        print(f"Checkpoint saved: {ckpt_path}")

        # free GPU memory before loading next model
        del mdl, tok
        if mname in _MODEL_CACHE:
            del _MODEL_CACHE[mname]
        torch.cuda.empty_cache()

    # --- temperature-normalized aggregation across all models and temperatures ---
    out_rows = []
    # Create expanded temperature list matching collected order: MODEL_NAMES x TEMPERATURES
    temp_list = []
    for _ in MODEL_NAMES:
        temp_list.extend(TEMPERATURES)
    for idx in range(len(flows)):
        arrs = collected[idx]  # list of probability lists
        # apply temperature-normalized softmax for each vector
        normed = []
        for p, T in zip(arrs, temp_list):
            vec = np.array(p, dtype=np.float64)
            # Re-scale to a *common* reference temperature of 1.0.
            # Original generation used T_gen = T; to reverse, approximate logits ≈ log p * T_gen,
            # then apply softmax at T_ref=1.  -> multiply, not divide.
            normed.append(softmax(np.log(vec + 1e-12) * T))
        # average and renormalize
        avg = np.mean(normed, axis=0)
        avg = avg / avg.sum()
        out_rows.append(avg.tolist())

    # --- save standalone soft‐label file WITH _id for alignment ---
    with open(out_path, "w", newline='') as f:
        writer = csv.writer(f)
        header = ["_id"] + CLS              # primary key column
        writer.writerow(header)
        for flow_row, row in zip(flows, out_rows):
            fid = flow_row["_id"]
            writer.writerow([fid] + [f"{x:.6f}" for x in row])
    print(f"Standalone soft-label file (with _id) saved: {out_path}")

if __name__ == "__main__":
    main()
