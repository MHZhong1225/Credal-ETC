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

Prompt_EN = """
### TASK
APPLICATION CLASSES (keep order): {cls}

### BACKGROUND INFORMATION
- This analysis combines high-level flow statistics with detailed packet-level characteristics derived from JSON data.
- Browsing: HTTPS traffic (TCP/443).
- Email: From a Thunderbird client (SMTP/S, POP3/SSL, IMAP/SSL).
- Chat: Instant messaging (Facebook, Hangouts, Skype, ICQ, AIM).
- Streaming: Multimedia streaming (YouTube, Vimeo).
- FileTransfer(FTP): File transfer (Skype, SFTP, FTPS).
- VoIP: Voice calls (Facebook, Hangouts, Skype).
- P2P: Peer-to-peer file sharing (BitTorrent).
- Note: "Not Available" means a field was empty for this specific flow.
---
### FLOW SUMMARY & ANALYSIS
1. Flow Profile:
- {flow_profile}
2. Transmission Pattern:
- {transmission_summary}
3. Application & Encryption Layer:
- {app_summary}
---
### REASONING INSTRUCTIONS (Chain of Thought)
1. Semantic Analysis: Briefly analyze the provided statistical profile and metadata. What primary application is suggested by the most specific indicators (e.g., SNI, DNS, User-Agent)?
2. Evidence of Composite Activity: Examine all input features (statistical and metadata). Are there indicators pointing to *multiple* application classes? For example, does a specific SNI (like for a chat service) coexist with generic Browse domains in DNS queries? Does a high data rate from the statistical profile contradict a typically low-traffic application type suggested by the metadata? State the conflicting evidence if found.
3. Probability Apportionment (Adjust):
    - Ground-truth Label: {true_label}.
    - Primary Task: Your main goal is to create a probability distribution. Start with the assumption that the provided {true_label} is the correct primary class.
    - Adjustment Composite Activity: If your analysis from Step 2 found clear, data-driven evidence of conflicting signals or composite activity, distribute the probability among the plausible classes. Assign the highest probability to the most likely one based on the strength of the evidence.
    - Tie-Breaker Rule: If ambiguity remains (e.g., two classes seem equally plausible based on the data), you MUST resolve it by assigning the highest probability to the provided {true_label}.
4. CRITICAL FINAL CHECK (Hard Limit Rule):
    - Before outputting, ensure your probability array follows this rule: There must be one and only one class with a probability of 0.7 or higher.
    - If your current distribution violates this rule, apply the "Tie-Breaker Rule" from Step 3 to fix it.
5. Apply the hard rules below.
### HARD RULES
    - Primary assumption: {true_label} is likely correct.
    - If two classes are tied for highest based on the evidence, pick the provided {true_label}.
    - Only when you have great, data-driven evidence of conflicting signals should you apportion significant probability to a secondary class. Otherwise, you will accept the original label.
### FINAL OUTPUT
# **Instruction:** Output **only** the single-line JSON array of {n_cls} probabilities. Do not include any explanation or code-block formatting. The array's order **must** correspond to {true_label}
"""

datasets = 'ISCXTor'
data_path = os.path.join('data', datasets , '1000') # ISCXVPN ISCXnonVPN ISCXTor USTCTFC
flows_path = os.path.join(data_path, "train.csv")
out_path = os.path.join(data_path,'1V', "soft_labels.csv")
if datasets == "ISCXVPN":
    CLS = ["VPN-filetransfer","VPN-VoIP","VPN-traP2P","VPN-Chat","VPN-Email","VPN-Streaming","VPN-Browse"]
    FEW_SHOT = ("""### Here are some examples of how to perform the analysis correctly: 
            --- Example 1: Clear Case ---
            [Input Features]:
            {
            "label": "VPN-Email",
            "statistical profile":...
            "dport": 53,
            "proto": "UDP",
            "dns_queries": "smtp.googlemail.com"
            }
            [Label]: "VPN-Email"
            [Expert Reasoning]:
            1.  Semantic Analysis: The DNS query for "smtp.googlemail.com" strongly indicates an email-related service (SMTP is the Simple Mail Transfer Protocol).
            2.  Evidence of Composite Activity: I will examine the input features for conflicting signals. The only available metadata is the DNS query, which unambiguously points to Email. There are no other domains or statistical data to suggest a second activity. Therefore, no conflicting evidence is found.
            3.  Probability Apportionment: The evidence overwhelmingly points to VPN-Email. I will assign a very high probability to this class.
            4.  CRITICAL FINAL CHECK: The proposed distribution [0,0,0,0,0.95,0,0.05] has one class >= 0.7. This is valid. The small probability for Browse accounts for the DNS activity itself.
            [Final JSON Output]:
            [0.0, 0.0, 0.0, 0.0, 0.95, 0.0, 0.05]

            --- Example 2: Ambiguous Evidence ---
            [Input Features]:
            {
            "label": "VPN-VoIP",
            "dport": 53,
            "proto": "UDP",
            "dns_queries": "clients6.google.com"
            }
            [Label]: "VPN-VoIP"
            [Expert Reasoning]:
            1.  Semantic Analysis: The label indicates a VoIP session. The DNS query "clients6.google.com" is a generic endpoint for many Google services, including Hangouts/Meet (which is VoIP), but also general background updates.
            2.  Evidence of Composite Activity: The DNS query "clients6.google.com" itself presents ambiguity. It's used for VoIP services like Google Meet, but also for general browser and OS connectivity checks. Therefore, this single data point could support both the VoIP and Browse classes. This ambiguity is evidence of a potential composite activity.
            3.  Probability Apportionment: The primary activity is given as VoIP. I will assign it the majority probability. A smaller portion will be assigned to VPN-Browse to account for the general-purpose nature of the DNS query evidence.
            4.  CRITICAL FINAL CHECK: The distribution [0,0.8,0,0,0,0,0.2] has one class >= 0.7. This is valid.
            [Final JSON Output]:
            [0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.2]

            --- Example 3: Tie-Breaker Rule ---
            [Input Features]:
            {
            "label": "VPN-Chat",
            "dport": 53,
            "proto": "UDP",
            "dns_queries": "www.facebook.com"
            }
            [Label]: "VPN-Chat"
            [Expert Reasoning]:
            1.  Semantic Analysis: The DNS query is for "www.facebook.com". This could be general Browse of Facebook, or it could be for the Facebook Chat service. This is ambiguous.
            2.  Evidence of Composite Activity: The domain "www.facebook.com" inherently supports multiple application classes. Accessing this domain is a clear instance of 'Browse'. However, the same domain is the platform for Facebook's 'Chat' service. Therefore, the metadata itself points to two plausible activities. This is strong evidence of composite functionality.
            3.  Probability Apportionment: I am uncertain between VPN-Chat and VPN-Browse. I must now apply the Tie-Breaker Rule. The rule states I must prioritize the provided Label. Therefore, I will assign the highest probability to VPN-Chat.
            4.  CRITICAL FINAL CHECK: The proposed distribution [0,0,0,0.85,0,0,0.15] has one class >= 0.7. This is valid.
            [Final JSON Output]:
            [0.0, 0.0, 0.0, 0.85, 0.0, 0.0, 0.15]\n"""
    )
elif datasets == "ISCXnonVPN":
    CLS = ["Filetransfer","VoIP","Chat","Email","Streaming","Browse"]
    FEW_SHOT = ("""### Here are some examples of how to perform the analysis correctly: 
            --- Example 1: Clear Case ---
            [Input Features]:
            {
            "label": "Email",
            "dport": 53,
            "proto": "UDP",
            "dns_queries": "smtp.googlemail.com"
            }
            [Label]: "Email"
            [Expert Reasoning]:
            1.  Semantic Analysis: The DNS query for "smtp.googlemail.com" points specifically to the Simple Mail Transfer Protocol, a clear indicator of the Email class.
            2.  Evidence of Composite Activity: I will examine the input features for conflicting signals. The only available metadata is the DNS query, which unambiguously points to Email. There are no other domains or statistical data to suggest a second activity. Therefore, no conflicting evidence is found.
            3.  Probability Apportionment: The evidence points singularly to Email. I will assign a very high probability to this class. The small residual probability for Browse accounts for the DNS activity itself.
            4.  CRITICAL FINAL CHECK: The distribution [0,0,0,0,0.95,0,0.05] has one class >= 0.7. This is valid.
            [Final JSON Output]:
            [0.0, 0.0, 0.0, 0.95, 0.0, 0.05]

            --- Example 2: Ambiguous Evidence ---
            [Input Features]:
            {
            "label": "VoIP",
            "dport": 53,
            "proto": "UDP",
            "dns_queries": "clients6.google.com"
            }
            [Label]: "VoIP"
            [Expert Reasoning]:
            1.  Semantic Analysis: The label is VoIP. The DNS query "clients6.google.com" is a known generic endpoint for many Google services.
            2.  Evidence of Composite Activity: The DNS query "clients6.google.com" itself presents ambiguity. It's used for VoIP services like Google Meet, but also for general browser and OS connectivity checks. Therefore, this single data point could support both the VoIP and Browse classes. This ambiguity is evidence of a potential composite activity.
            3.  Probability Apportionment: The primary activity is given as VoIP. I will assign it the majority probability. A smaller portion will be assigned to Browse to account for the general-purpose nature of the DNS query evidence.
            4.  CRITICAL FINAL CHECK: The distribution [0,0.8,0,0,0,0,0.2] has one class >= 0.7. This is valid.
            [Final JSON Output]:
            [0.0, 0.8, 0.0, 0.0, 0.0, 0.2]

            --- Example 3: Overlapping Functions ---
            [Input Features]:
            {
            "label": "Chat",
            "dport": 53,
            "proto": "UDP",
            "dns_queries": "www.facebook.com"
            }
            [Label]: "Chat"
            [Expert Reasoning]:
            1.  Semantic Analysis: The DNS query is for "www.facebook.com".
            2.  Evidence of Composite Activity: The domain "www.facebook.com" inherently supports multiple application classes. Accessing this domain is a clear instance of 'Browse'. However, the same domain is the platform for Facebook's 'Chat' service. Therefore, the metadata itself points to two plausible activities. This is strong evidence of composite functionality.
            3.  Probability Apportionment: I am faced with evidence supporting both Chat and Browse. I must apply the Tie-Breaker Rule. The rule requires me to prioritize the provided Label. Therefore, I will assign the highest probability to Chat.
            4.  CRITICAL FINAL CHECK: The distribution [0,0,0,0.85,0,0,0.15] has one class >= 0.7. This is valid.
            [Final JSON Output]:
            [0.0, 0.0, 0.85, 0.0, 0.0, 0.15]\n"""
    )
elif datasets == "ISCXTor":
    CLS = ["FTP","VoIP","Chat","Email","Streaming","Browsing","P2P"]
    FEW_SHOT = """### EXAMPLE 1: Clear-cut Web Browse ###
        ### COMPREHENSIVE FLOW ANALYSIS

        A. HIGH-LEVEL FLOW PROFILE
        - Protocol & Port: TCP on Dst-Port 443
        - Duration: 15.51 s
        - Flow Rate: 20.1 Pkts/s, 8500.5 Bytes/s
        - Average Packet Size: 423.1 Bytes
        - Protocol Stack: eth:ethertype:ip:tcp:tls
        *Analyst's Note: The high-level profile gives a general overview. The protocol stack shows the encapsulation layers.*

        B. DETAILED PACKET-LEVEL CHARACTERISTICS (from JSON)
        - IP Time-To-Live (TTL): Mean=63.9, StdDev=0.2
        *Analyst's Note: TTL values can sometimes hint at the sender's operating system or the network path distance.*
        - TCP Data Length: Mean=350.2, StdDev=450.8, Max=1460
        *Analyst's Note: The distribution of TCP data length reveals application data chunking patterns. High variance might suggest interactive traffic, while consistent large values suggest bulk transfer.*
        - TCP Window Size: Mean=64200, Max=65535
        *Analyst's Note: Window size is influenced by the OS network stack and can be a useful fingerprinting feature.*
        - TLS Record Length: Mean=330.5, StdDev=440.1
        *Analyst's Note: For encrypted traffic, TLS record size distribution is a key indicator for identifying applications like Browse, streaming, or chat.*

        ### REASONING INSTRUCTIONS (Chain of Thought)
        1.  Synthesize Profile: The flow is over TCP/443, the standard port for HTTPS, which strongly suggests 'Browse'. The statistics show moderate duration and packet rates. The key evidence is the high standard deviation in both TCP and TLS data lengths (StdDev > Mean is a strong signal of variance), which is characteristic of interactive web Browse (many small request/control packets mixed with varied-sized content packets like images and text).
        2.  Evidence of Composite Activity: No strong evidence of other activities. The statistical profile aligns perfectly with the 'Browse' class.
        3.  Probability Apportionment (Adjust): The ground-truth label is 'Browse'. All evidence points to this single class. Therefore, I will assign a very high probability to 'Browse'.
        4.  CRITICAL FINAL CHECK (Hard Limit Rule): A high probability for 'Browse' (e.g., > 0.9) will satisfy the rule of having one and only one class >= 0.7.
        5.  Apply the hard rules below. The evidence is not conflicting, so I will stick with the primary class.

        ### HARD RULES
        - Primary assumption: Browse is likely correct.
        - If two classes are tied for highest based on the evidence, pick the provided Browse.
        - Only when you have great, data-driven evidence of conflicting signals should you apportion significant probability to a secondary class. Otherwise, you will accept the original label.

        ### FINAL OUTPUT
        [0.01, 0.01, 0.01, 0.01, 0.01, 0.94, 0.01]"""
elif datasets == "USTCTFC":
    CLS = ["Cridex","Geodo","Htbot","Miuref","Neris","Nsis-ay","Shifu","Tinba","Virut","Zeus","Benign"]
    FEW_SHOT = ("""## EXAMPLE 1: Malware (Tinba C&C) ##
        ### FLOW SUMMARY & ANALYSIS
        1. Flow Profile:
        - Protocol: TCP on Dst-Port 80, Duration: 2.15s, Packets: 10, Avg Pkt Size: 226.4 B
        2. Transmission Pattern:
        - Payload Size (L4): Avg 180.1 B, StdDev 50.3 B (stable). Packet Timing: Avg IAT 215.00 ms (bursty).
        3. Application & Encryption Layer:
        - Plaintext Protocol Found: HTTP, Sequence: /forum/gate.php

        ### REASONING INSTRUCTIONS (Chain of Thought)
        1.  Synthesize Profile: The flow is short, bursty, and uses plaintext HTTP on port 80.
        2.  Search for Signatures: The application layer summary is a "smoking gun". The HTTP request to "/forum/gate.php" is a known C&C signature for the Tinba malware. The stable payload size further supports an automated, non-interactive process.
        3.  Probability Apportionment (Adjust): The ground-truth is 'Tinba'. The evidence from the application summary is definitive. Assign very high probability to 'Tinba'.
        4.  CRITICAL FINAL CHECK (Hard Limit Rule): A high probability for 'Tinba' is valid.
        5.  Apply the hard rules below.
        ### HARD RULES
        - Primary assumption: Tinba is likely correct.
        - If evidence is ambiguous, prioritize the provided Tinba.
        - Apportion probability to other classes only when there is strong, data-driven evidence.

        ### FINAL OUTPUT
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.98, 0.0, 0.0, 0.02]

        ---

        ## EXAMPLE 2: Benign Browsing ##
        ### FLOW SUMMARY & ANALYSIS
        1. Flow Profile:
        - Protocol: TCP on Dst-Port 443, Duration: 15.51s, Packets: 302, Avg Pkt Size: 423.1 B
        2. Transmission Pattern:
        - Payload Size (L4): Avg 350.2 B, StdDev 450.8 B (highly variable). Packet Timing: Avg IAT 51.20 ms (bursty).
        3. Application & Encryption Layer:
        - TLS Encrypted. Record Size: Avg 330.5 B, StdDev 440.1 B.
        ### REASONING INSTRUCTIONS (Chain of Thought)
        1.  Synthesize Profile: This is a standard TLS-encrypted flow of moderate duration.
        2.  Search for Signatures: The key indicators are in the transmission pattern. Both the payload size and TLS record size are "highly variable" (StdDev > Mean). This pattern of varied packet sizes is characteristic of interactive user web browsing, where many small and large resources are loaded. This strongly points to 'Benign' traffic.
        3.  Probability Apportionment (Adjust): The ground-truth is 'Benign'. All evidence aligns with this classification. Assign high probability to 'Benign'.
        4.  CRITICAL FINAL CHECK (Hard Limit Rule): A high probability for 'Benign' is valid.
        5.  Apply the hard rules below.
        ### HARD RULES
        - Primary assumption: Benign is likely correct.
        - If evidence is ambiguous, prioritize the provided Benign.
        - Apportion probability to other classes only when there is strong, data-driven evidence.

        ### FINAL OUTPUT
        [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.9]
    """)
    Prompt_EN = """### TASK
        TRAFFIC CLASSES (keep order): {cls}

        ### BACKGROUND INFORMATION
        - This is a malware traffic classification task. The goal is to identify specific malware families or classify the traffic as Benign.
        - Malware Families (General Traits):
        - Cridex, Geodo, Zeus, Shifu, Tinba: Banking trojans. Often use HTTP/HTTPS for C&C communication, sometimes with specific URI patterns or POST requests.
        - Htbot, Miuref, Neris, Nsis-ay, Virut: Bots, worms, and backdoors. Traffic can be diverse, including custom protocols over TCP/UDP, IRC-like patterns, or HTTP/HTTPS C&C. Look for unusual ports, regular beaconing (heartbeats), or non-browser-like TLS patterns.
        - Benign: Normal user traffic, including standard web Browse (HTTP/HTTPS), email, etc. Typically has high variance in packet sizes and timings due to interactive user behavior.
        - Note: "Not Available" means a field was empty for this specific flow.
        ---
        ### COMPREHENSIVE FLOW ANALYSIS
        - This is a malware traffic classification task. The goal is to identify specific malware families or classify the traffic as Benign.
        - Malware Signatures: Look for non-interactive patterns like stable packet sizes, regular/bursty timing (beaconing), or specific plaintext protocols (HTTP C&C).
        - Benign Signatures: Normal user traffic usually has highly variable packet sizes and bursty timings, often using standard TLS encryption for browsing.
        ---
        ### FLOW SUMMARY & ANALYSIS
        1. Flow Profile:
        - {flow_profile}
        2. Transmission Pattern:
        - {transmission_summary}
        3. Application & Encryption Layer:
        - {app_summary}
        ---
        ### REASONING INSTRUCTIONS (Chain of Thought)
        1.  Analyze for Anomalies: Scrutinize the entire profile. Does the traffic use a non-standard port for a common protocol? Is the packet size distribution (mean vs. std dev) regular and uniform, or highly variable? Does the flow rate and duration suggest automated beaconing (short, periodic) or bulk data transfer?
        2.  Search for Signatures: Compare the observed patterns with the background information. Do the HTTP features (URI, User-Agent) match known C&C patterns (like Tinba)? Do the statistical patterns (e.g., low variance in packet size on a TLS flow) suggest a bot (like Htbot)? Or does the overall profile look like typical, interactive 'Benign' web Browse?
        3.  Probability Apportionment (Adjust):
            - Ground-truth Label: {true_label}.
            - Start with the assumption that {true_label} is correct.
            - If your analysis reveals strong evidence pointing to a specific class (e.g., a known C&C URI for Tinba), assign a high probability to that class.
            - If the evidence is ambiguous (e.g., TLS traffic that could be Benign Browse or a stealthy bot), use the Tie-Breaker Rule: assign the highest probability to the provided {true_label}.
        4.  CRITICAL FINAL CHECK (Hard Limit Rule):
            - Ensure your probability array has one and only one class with a probability of 0.7 or higher.
            - If not, apply the Tie-Breaker Rule to fix it.
        5.  Apply the hard rules below.

        ### HARD RULES
        - Primary assumption: {true_label} is likely correct.
        - If evidence is ambiguous, prioritize the provided {true_label}.
        - Apportion probability to other classes only when there is strong, data-driven evidence.

        ### FINAL OUTPUT
        # **Instruction:** Output **only** the single-line JSON array of {n_cls} probabilities. The array's order **must** correspond to {cls}.
"""

SYSTEM_MSG = ("You are an expert annotator for encrypted-traffic classification. Given a flow, estimate the probability (0-1) that it belongs to each application class." "Return probabilities only.")

# You will output **one single-line JSON array** of {n_cls} probabilities for the application classes listed below.


# **Instruction:** Output **only** the single-line JSON array of {n_cls} probabilities. Do not include any explanation or code-block formatting.
# **Instruction:** Output your judgment and reasoning process in **a concise paragraph**.


# --- Models and Temperatures ---
MODEL_NAMES = [
    # "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-8B-FP8",
]
# TEMPERATURES = [0.1, 0.2, 0.5, 0.7, 1.0]
# TEMPERATURES = [0.1, 0.2, 1]
TEMPERATURES = [1]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
_MODEL_CACHE = {}

def build_messages(row):
    """
    为CSV行数据构建精简的、摘要式的messages。
    该函数将原始统计数据提炼成几个关键的摘要字符串。
    """
    vals = row.copy()

    # --- 1. 将所有可能用到的字段转换为正确的数值类型 ---
    # (这个列表可以保持完整，因为它只用于类型转换，不影响最终输出)
    if datasets == 'USTCTFC':
        numeric_keys_to_convert = [
            'duration','average_pkt_size', 'packet_count', 'json_frame_time_delta_mean', 
            'json_frame_time_delta_std', 'json_ip_ttl_mean', 'json_ip_ttl_std', 
            'json_tcp_len_mean', 'json_tcp_len_std', 'json_tcp_len_max', 'json_udp_len_mean', 
            'json_udp_len_std', 'json_udp_len_max', 'json_tcp_window_size_mean', 
            'json_tls_record_length_mean', 'json_tls_record_length_std'
        ]
    elif datasets == 'ISCXTor' :
        numeric_keys_to_convert = [
            'duration', 'total_fiat', 'min_fiat', 'max_fiat', 'mean_fiat', 'std_fiat',
            'total_biat', 'min_biat', 'max_biat', 'mean_biat', 'std_biat', 'min_flowiat',
            'max_flowiat', 'mean_flowiat', 'std_flowiat', 'flowPktsPerSecond',
            'flowBytesPerSecond', 'average_pkt_size', 'ip_ttl_min', 'ip_ttl_max',
            'ip_ttl_mean', 'ip_ttl_std', 'ip_ttl_total', 'ip_ttl_p25', 'ip_ttl_p50',
            'ip_ttl_p75', 'ip_flags_df_min', 'ip_flags_df_max', 'ip_flags_df_mean',
            'ip_flags_df_std', 'ip_flags_df_total', 'ip_flags_df_p25',
            'ip_flags_df_p50', 'ip_flags_df_p75', 'tcp_len_min', 'tcp_len_max',
            'tcp_len_mean', 'tcp_len_std', 'tcp_len_total', 'tcp_len_p25',
            'tcp_len_p50', 'tcp_len_p75', 'tcp_hdr_len_min', 'tcp_hdr_len_max',
            'tcp_hdr_len_mean', 'tcp_hdr_len_std', 'tcp_hdr_len_total',
            'tcp_hdr_len_p25', 'tcp_hdr_len_p50', 'tcp_hdr_len_p75',
            'tcp_window_size_min', 'tcp_window_size_max', 'tcp_window_size_mean',
            'tcp_window_size_std', 'tcp_window_size_total', 'tcp_window_size_p25',
            'tcp_window_size_p50', 'tcp_window_size_p75', 'tls_record_length_min',
            'tls_record_length_max', 'tls_record_length_mean', 'tls_record_length_std',
            'tls_record_length_total', 'tls_record_length_p25',
            'tls_record_length_p50', 'tls_record_length_p75'
        ]
    else:
        numeric_keys_to_convert = [
            'duration','total_fiat','min_fiat','max_fiat','mean_fiat','std_fiat','total_biat','min_biat','max_biat',
            'mean_biat','std_biat','min_flowiat','max_flowiat','mean_flowiat','std_flowiat','flowPktsPerSecond',
            'flowBytesPerSecond','min_active','mean_active','max_active','std_active','min_idle','mean_idle','max_idle',
            'std_idle','average_pkt_size','cov_iat','active_idle_ratio','burstiness_rate','sni','quic_sni','dns_queries',
            'http_host','cert_dns_names','cert_subject','cert_issuer','http_user_agent'
        ]

    for key in numeric_keys_to_convert:
        try:
            vals[key] = float(vals.get(key, 0.0))
        except (ValueError, TypeError):
            vals[key] = 0.0

    # --- 2. 生成摘要信息 ---

    # a. 流量基本画像
    proto = vals.get('proto', 'N/A')
    dport = vals.get('dport', 0)
    duration = vals.get('duration', 0.0)
    pkt_count = vals.get('packet_count', 0)
    avg_pkt_size = vals.get('average_pkt_size', 0.0)
    flow_profile = f"Protocol: {proto} on Dst-Port {dport}, Duration: {duration:.2f}s, Packets: {pkt_count:.0f}, Avg Pkt Size: {avg_pkt_size:.1f} B"

    # b. 传输模式摘要 (Timing & Size)
    is_udp = proto == 'UDP'
    l4_len_mean = vals.get('json_udp_len_mean', 0.0) if is_udp else vals.get('json_tcp_len_mean', 0.0)
    l4_len_std = vals.get('json_udp_len_std', 0.0) if is_udp else vals.get('json_tcp_len_std', 0.0)
    time_delta_mean = vals.get('json_frame_time_delta_mean', 0.0) * 1000 # to ms
    time_delta_std = vals.get('json_frame_time_delta_std', 0.0) * 1000 # to ms

    size_variability = "stable"
    if l4_len_mean > 0 and (l4_len_std / l4_len_mean) > 0.5:
        size_variability = "highly variable"
    
    timing_variability = "regular"
    if time_delta_mean > 0 and (time_delta_std / time_delta_mean) > 1.0:
        timing_variability = "bursty"

    transmission_summary = (f"Payload Size (L4): Avg {l4_len_mean:.1f} B, StdDev {l4_len_std:.1f} B ({size_variability}). "
                            f"Packet Timing: Avg IAT {time_delta_mean:.2f} ms ({timing_variability}).")

    # c. 加密与应用层摘要
    tls_len_mean = vals.get('json_tls_record_length_mean', 0.0)
    app_summary = "Not encrypted or no app data found."
    if tls_len_mean > 0:
        tls_len_std = vals.get('json_tls_record_length_std', 0.0)
        app_summary = f"TLS Encrypted. Record Size: Avg {tls_len_mean:.1f} B, StdDev {tls_len_std:.1f} B."
    else:
        # 寻找任何一个可用的明文协议特征
        plaintext_keys = [
            'json_http_request_uri_sequence', 'json_stun_type_sequence', 
            'json_pop_command_sequence', 'json_smtp_command_sequence',
            'json_aim_family_sequence'
        ]
        for key in plaintext_keys:
            value = vals.get(key)
            if isinstance(value, str) and value.strip() and value != 'Not Available':
                protocol_name = key.split('_')[1].upper()
                app_summary = f"Plaintext Protocol Found: {protocol_name}, Sequence: {value}"
                break
    
    # --- 3. 准备最终传入Prompt的字典 ---
    final_vals = {
        'flow_profile': flow_profile,
        'transmission_summary': transmission_summary,
        'app_summary': app_summary,
        'true_label': vals.get('label', ''),
        'cls': str(CLS),
        'n_cls': len(CLS)
    }


    user_content = FEW_SHOT + Prompt_EN.format(**final_vals)
    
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
            header = ["flow_id"] + CLS            # assumes column named 'flow_id' exists
            w.writerow(header)

            for flow_row, probs in zip(flows, model_rows):
                fid = flow_row["flow_id"]           # primary key from original CSV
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
            normed.append(softmax(np.log(vec + 1e-12) / T))
        # average and renormalize
        avg = np.mean(normed, axis=0)
        avg = avg / avg.sum()
        out_rows.append(avg.tolist())

    # --- save standalone soft‐label file WITH _id for alignment ---
    with open(out_path, "w", newline='') as f:
        writer = csv.writer(f)
        header = ["flow_id"] + CLS              # primary key column
        writer.writerow(header)
        for flow_row, row in zip(flows, out_rows):
            fid = flow_row["flow_id"]
            writer.writerow([fid] + [f"{x:.6f}" for x in row])
    print(f"Standalone soft-label file (with _id) saved: {out_path}")

if __name__ == "__main__":
    main()
