from scipy.special import softmax
parser.add_argument(
    '--temps', type=float, nargs='+', default=[0.4,0.8,1.2],
    help='Temperature list, one value per model/probability vector')
# ---------- aggregate ----------
lambda_vec = np.mean(probs_list, axis=0)
lambda_vec = lambda_vec / lambda_vec.sum()

# ---------- aggregate (temperature-normalised mean) ----------
# temperatures should be aligned with probs_list order.
# default: [0.4, 0.8, 1.2] or read from CLI --temps
T_list = args.temps                # e.g. [0.4,0.8,1.2]
assert len(T_list) == len(probs_list), \
    "temperature list length must equal number of probability vectors"

normed = []
for p, T in zip(probs_list, T_list):
    # avoid log(0) with small epsilon
    normed.append(softmax(np.log(p + 1e-12) / T))
lambda_vec = np.mean(normed, axis=0)
lambda_vec = lambda_vec / lambda_vec.sum()  # final normalisation

